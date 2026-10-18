"""Attachment routes (Phase 7 item 32). The work is in services/attachments.py."""

import logging
from datetime import timedelta
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from sqlalchemy import Engine
from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import Attachment, now
from ..providers import get_provider
from ..services import attachments as service
from ..services import chat_tree
from .deps import SessionDep

log = logging.getLogger(__name__)
router = APIRouter()


def to_dict(a: Attachment) -> dict:
    return {
        "id": a.id,
        "message_id": a.message_id,
        "kind": a.kind,
        "filename": a.filename,
        "mime": a.mime,
        "size": a.size,
        "text_chars": len(a.text) if a.text else 0,
    }


def for_messages(session: Session, message_ids: list[str]) -> dict[str, list[Attachment]]:
    out: dict[str, list[Attachment]] = {}
    if not message_ids:
        return out
    rows = session.exec(
        select(Attachment).where(col(Attachment.message_id).in_(message_ids)).order_by(col(Attachment.created_at))
    )
    for a in rows:
        out.setdefault(a.message_id or "", []).append(a)
    return out


def link(session: Session, ids: list[str], message_id: str) -> None:
    """Attach composer files to the message being sent."""
    if len(ids) > service.MAX_PER_MESSAGE:
        raise AppError("TOO_MANY_ATTACHMENTS", limit=service.MAX_PER_MESSAGE)
    for attachment_id in ids:
        a = session.get(Attachment, attachment_id)
        if a is None or a.message_id is not None:
            raise AppError("ATTACHMENT_NOT_FOUND", 404, attachment_id=attachment_id)
        a.message_id = message_id
        session.add(a)


def copy_to(session: Session, source_message_id: str, target_message_id: str) -> None:
    """Branch and edit: the new message keeps the same files (the file itself is shared)."""
    for a in for_messages(session, [source_message_id]).get(source_message_id, []):
        session.add(
            Attachment(
                message_id=target_message_id,
                **{k: getattr(a, k) for k in ("kind", "filename", "mime", "size", "path", "sha256", "text")},
            )
        )


@router.post("/api/attachments")
async def upload(request: Request, session: SessionDep, filename: str = "") -> dict:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > service.MAX_BYTES:
            raise AppError("FILE_TOO_LARGE", limit=service.MAX_BYTES)
    data = bytes(data)
    if not data:
        raise AppError("DOCUMENT_EMPTY")
    name = Path(filename.replace("\\", "/")).name[:200] or "file"
    kind, mime, ext = service.classify(name, data)
    text = service.extract(ext, data) if kind == "document" else service.image_text(data)
    rel, sha = service.store(request.app.state.cfg.data_dir, data, ext)
    a = Attachment(kind=kind, filename=name, mime=mime, size=len(data), path=rel, sha256=sha, text=text)
    session.add(a)
    session.commit()
    session.refresh(a)
    return to_dict(a)


@router.get("/api/attachments/{attachment_id}")
def download(attachment_id: str, request: Request, session: SessionDep) -> FileResponse:
    a = session.get(Attachment, attachment_id)
    if a is None:
        raise AppError("ATTACHMENT_NOT_FOUND", 404, attachment_id=attachment_id)
    path = request.app.state.cfg.data_dir / a.path
    if not path.is_file():
        raise AppError("ATTACHMENT_NOT_FOUND", 404, attachment_id=attachment_id)
    headers = {"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'"}
    # Only the checked image types are shown inline; everything else downloads.
    disposition = "inline" if a.kind == "image" else "attachment"
    return FileResponse(
        path, media_type=a.mime, filename=a.filename, content_disposition_type=disposition, headers=headers
    )


@router.delete("/api/attachments/{attachment_id}")
def remove(attachment_id: str, request: Request, session: SessionDep) -> dict:
    """Take a file out of the composer (only before it is sent)."""
    a = session.get(Attachment, attachment_id)
    if a is None or a.message_id is not None:
        raise AppError("ATTACHMENT_NOT_FOUND", 404, attachment_id=attachment_id)
    session.delete(a)
    session.commit()
    _delete_unused_file(session, request.app.state.cfg.data_dir, a.path)
    return {"deleted": attachment_id}


def _delete_unused_file(session: Session, data_dir: Path, rel: str) -> None:
    if session.exec(select(Attachment.id).where(Attachment.path == rel)).first() is None:
        (data_dir / rel).unlink(missing_ok=True)


@router.get("/api/chats/{chat_id}/vision")
async def vision_state(chat_id: str, session: SessionDep) -> dict:
    """Whether the chat's model can see images (shown in the composer before sending)."""
    chat = chat_tree.get_chat(session, chat_id)
    if not chat.provider or not chat.model:
        return {"available": False, "reason": "NO_MODEL_SELECTED"}
    try:
        ok = await get_provider(chat.provider, session).supports_vision(chat.model)
    except AppError as e:
        return {"available": False, "reason": e.code}
    return {"available": ok, "reason": None if ok else "VISION_UNSUPPORTED"}


def cleanup(engine: Engine, data_dir: Path) -> int:
    """At startup: drop composer files never sent (older than a day) and files no row uses."""
    removed = 0
    with Session(engine) as s:
        cutoff = now() - timedelta(days=1)
        for a in s.exec(select(Attachment).where(col(Attachment.message_id).is_(None), Attachment.created_at < cutoff)):
            s.delete(a)
        s.commit()
        used = set(s.exec(select(Attachment.path)).all())
    folder = data_dir / service.FOLDER
    if folder.is_dir():
        for f in folder.iterdir():
            if f.is_file() and f"{service.FOLDER}/{f.name}" not in used:
                f.unlink(missing_ok=True)
                removed += 1
    return removed
