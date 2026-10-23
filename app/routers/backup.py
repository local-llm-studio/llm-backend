"""Backup and restore routes (Phase 7 item 31). The work is in services/backup.py."""

import asyncio
import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlmodel import Session, select

from ..db import alembic_config, get_engine, init_engine, migrate, recover_interrupted
from ..errors import AppError
from ..models import Message
from ..services import backup as service
from . import settings as settings_router
from .deps import SessionDep

log = logging.getLogger(__name__)
router = APIRouter()

NAME = re.compile(rf"^{service.NAME_PREFIX}[0-9A-Za-z_-]+\.zip$")
INCOMING = "incoming-restore.zip"
MAX_UPLOAD = 20 * 1024**3
SCHEDULE_DAYS = {"daily": 1, "weekly": 7}


def backup_folder(request: Request, values: dict) -> Path:
    return Path(values["backup.folder"]) if values["backup.folder"] else request.app.state.cfg.backups_dir


def _include(values: dict) -> list[str]:
    return [name for name in service.FOLDERS if values.get(f"backup.include_{name}")]


def _ais(session, values: dict) -> list[dict]:
    """The My AI folders to include (Phase 17: to move to another PC)."""
    if not values.get("backup.include_myai"):
        return []
    from ..models import AIProfile

    return [{"id": p.id, "name": p.name, "folder": p.folder} for p in session.exec(select(AIProfile)) if p.folder]


@router.get("/api/backup")
def list_backups(request: Request, session: SessionDep) -> dict:
    values = settings_router.read_all(session)
    folder = backup_folder(request, values)
    return {"folder": str(folder), "backups": service.list_backups(folder) if folder.is_dir() else []}


@router.post("/api/backup")
async def create_backup(request: Request, session: SessionDep) -> dict:
    values = settings_router.read_all(session)
    cfg = request.app.state.cfg
    ais, models = _ais(session, values), bool(values.get("backup.include_myai_models"))
    return await asyncio.to_thread(
        service.create, cfg.data_dir, backup_folder(request, values), _include(values), "manual", ais, models
    )


@router.get("/api/backup/file/{name}")
def download_backup(name: str, request: Request, session: SessionDep) -> FileResponse:
    if not NAME.match(name):
        raise AppError("BACKUP_NOT_FOUND", 404)
    path = backup_folder(request, settings_router.read_all(session)) / name
    if not path.is_file():
        raise AppError("BACKUP_NOT_FOUND", 404)
    return FileResponse(path, media_type="application/zip", filename=name)


def _source(request: Request, session, name: str) -> Path:
    if name == INCOMING:
        path = request.app.state.cfg.backups_dir / INCOMING
    elif NAME.match(name):
        path = backup_folder(request, settings_router.read_all(session)) / name
    else:
        raise AppError("BACKUP_NOT_FOUND", 404)
    if not path.is_file():
        raise AppError("BACKUP_NOT_FOUND", 404)
    return path


def _migrations(request: Request):
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(alembic_config(request.app.state.cfg.db_path))


@router.post("/api/backup/upload")
async def upload_backup(request: Request) -> dict:
    """A backup zip chosen in the browser (raw body). It is only checked here, not restored."""
    target = request.app.state.cfg.backups_dir / INCOMING
    target.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with open(target, "wb") as out:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD:
                out.close()
                target.unlink(missing_ok=True)
                raise AppError("BACKUP_INVALID", reason="too_large")
            out.write(chunk)
    preview = await asyncio.to_thread(service.inspect, target, _migrations(request))
    return {"name": INCOMING, "manifest": preview}


@router.get("/api/backup/check/{name}")
async def check_backup(name: str, request: Request, session: SessionDep) -> dict:
    path = _source(request, session, name)
    return {"name": name, "manifest": await asyncio.to_thread(service.inspect, path, _migrations(request))}


class RestoreBody(BaseModel):
    name: str


@router.post("/api/backup/restore")
async def restore_backup(body: RestoreBody, request: Request, session: SessionDep) -> dict:
    path = _source(request, session, body.name)
    cfg = request.app.state.cfg
    if session.exec(select(Message).where(Message.status == "streaming")).first() or request.app.state.indexer.progress:
        raise AppError("RESTORE_BUSY", 409)
    manifest = await asyncio.to_thread(service.inspect, path, _migrations(request))
    session.close()
    # The current data first, with everything, so the restore can be undone.
    before = await asyncio.to_thread(
        service.create, cfg.data_dir, cfg.backups_dir, list(service.FOLDERS), "before-restore"
    )
    request.app.state.approvals.cancel()
    get_engine().dispose()
    try:
        replaced = await asyncio.to_thread(service.restore, path, cfg.data_dir)
        await asyncio.to_thread(migrate, cfg.db_path, cfg.backups_dir)  # an older backup is upgraded
    finally:
        engine = init_engine(cfg.db_path)
    recover_interrupted(engine)
    # Phase 17: the AI folders, at their old path when that drive exists here, else in this PC's
    # My AI folder; each AI's folder in the database follows
    from ..models import AIProfile
    from ..services import myai as myai_service

    with Session(engine) as s:
        values = settings_router.read_all(s)
        fallback = myai_service.root(values, cfg.data_dir)
        if not (fallback.anchor and Path(fallback.anchor).exists()):
            fallback = myai_service.default_root(cfg.data_dir)
        ais = await asyncio.to_thread(service.restore_ais, cfg.data_dir, manifest, fallback)
        for moved in ais:
            profile = s.get(AIProfile, moved["id"])
            if profile and profile.folder != moved["to"]:
                profile.folder = moved["to"]
                s.add(profile)
        s.commit()
        missing = service.missing_paths(values)
    if body.name == INCOMING:
        path.unlink(missing_ok=True)
    log.info("Restored %s (before: %s, folders: %s)", path, before["name"], replaced)
    return {"restored": manifest, "before": before, "replaced": replaced, "ais": ais, "missing_paths": missing}


async def scheduled_backups(app, every: float = 3600.0) -> None:
    """Daily or weekly backups to the chosen folder, keeping the newest N (Settings)."""
    while True:
        try:
            await asyncio.to_thread(run_schedule_once, app)
        except Exception:
            log.exception("Scheduled backup failed")
        await asyncio.sleep(every)


def run_schedule_once(app, now: datetime | None = None) -> dict | None:
    now = now or datetime.now(UTC)
    with Session(get_engine()) as s:
        values = settings_router.read_all(s)
    days = SCHEDULE_DAYS.get(values["backup.schedule"])
    if not days:
        return None
    last = values["backup.last_scheduled"]
    if last and now - datetime.fromisoformat(last) < timedelta(days=days):
        return None
    cfg = app.state.cfg
    folder = Path(values["backup.folder"]) if values["backup.folder"] else cfg.backups_dir
    made = service.create(cfg.data_dir, folder, _include(values), "scheduled")
    service.prune(folder, values["backup.keep"], "scheduled")
    with Session(get_engine()) as s:
        settings_router.write(s, {"backup.last_scheduled": now.isoformat()}, cfg.host_allowlist)
    return made
