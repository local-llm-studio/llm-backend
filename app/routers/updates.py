"""Update check routes. Nothing here runs unless the user switched updates on (Settings)."""

from datetime import UTC, datetime

from fastapi import APIRouter, Request

from ..errors import AppError
from ..services import backup as backup_service
from ..services import updates as service
from . import settings as settings_router
from .deps import SessionDep

router = APIRouter()


def _enabled(session) -> dict:
    values = settings_router.read_all(session)
    if not values["updates.enabled"]:
        raise AppError("UPDATES_DISABLED", 403)
    return values


@router.get("/api/updates")
def status(request: Request) -> dict:
    u = request.app.state.updater
    return {
        "current": service.__version__,
        "release": request.app.state.update_release,
        "download": u.download.as_dict() if u.download else None,
    }


@router.post("/api/updates/check")
def check(request: Request, session: SessionDep) -> dict:
    """Ask the configured feed for the latest release (sends only the app version)."""
    values = _enabled(session)
    release = service.fetch_latest(values["updates.feed_url"], getattr(request.app.state, "update_transport", None))
    request.app.state.update_release = release
    settings_router.write(
        session, {"updates.last_check": datetime.now(UTC).isoformat()}, request.app.state.cfg.host_allowlist
    )
    return status(request)


@router.post("/api/updates/download")
def download(request: Request, session: SessionDep) -> dict:
    _enabled(session)
    release = request.app.state.update_release
    if not release:
        raise AppError("UPDATE_NOT_CHECKED")
    request.app.state.updater.start(release)
    return status(request)


@router.post("/api/updates/cancel")
def cancel(request: Request) -> dict:
    request.app.state.updater.cancel()
    return status(request)


@router.post("/api/updates/prepare")
def prepare(request: Request, session: SessionDep) -> dict:
    """Before installing: back up everything, then hand over the verified installer's path."""
    _enabled(session)
    installer = request.app.state.updater.verified_installer()
    if installer is None:
        raise AppError("UPDATE_NOT_READY")
    if request.app.state.training.busy():
        # installing closes the app: a run that has not saved a checkpoint would be lost
        raise AppError("UPDATE_TRAINING_RUNNING", 409)
    cfg = request.app.state.cfg
    before = backup_service.create(cfg.data_dir, cfg.backups_dir, list(backup_service.FOLDERS), "before-update")
    return {"installer": str(installer), "backup": before["path"]}
