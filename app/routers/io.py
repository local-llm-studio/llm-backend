"""Export, import and share. Files are produced here and saved by the browser; nothing is uploaded."""

import json

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..db import get_engine
from ..errors import AppError
from ..services import chat_tree, chatlogs, exporting, importing, share, text_import
from .deps import SessionDep

router = APIRouter()

MAX_IMPORT_BYTES = 100 * 1024 * 1024


class ShareBody(BaseModel):
    format: str = "html"
    scope: str = "all"
    message_ids: list[str] = Field(default_factory=list, max_length=10_000)
    include_system: bool = False
    include_versions: bool = False
    show_meta: bool = True
    redact: bool = True
    include_images: bool = False
    strip_image_metadata: bool = True


@router.get("/api/chats/{chat_id}/export")
def export_chat(chat_id: str, session: SessionDep, format: str = "json") -> dict:
    chat = chat_tree.get_chat(session, chat_id)
    name = exporting.safe_filename(chat.title)
    if format == "md":
        text = exporting.flat_to_markdown(exporting.flat_chat(session, chat))
        return {"filename": f"{name}.md", "mime": "text/markdown", "content": text}
    if format == "json":
        data = {"format": exporting.FORMAT, "version": exporting.VERSION, "chats": [exporting.full_chat(session, chat)]}
        return {"filename": f"{name}.json", "mime": "application/json", "content": exporting.dumps(data)}
    raise AppError("INVALID_FORMAT", format=format)


@router.get("/api/export/all")
def export_all(session: SessionDep) -> dict:
    return {
        "filename": "local-llm-studio-chats.json",
        "mime": "application/json",
        "content": exporting.dumps(exporting.export_all(session)),
    }


@router.post("/api/import")
async def import_chats(request: Request, session: SessionDep, filename: str = "") -> dict:
    """JSON (this app or the old logger), or this app's Markdown / HTML files."""
    body = await request.body()
    if len(body) > MAX_IMPORT_BYTES:
        raise AppError("IMPORT_TOO_LARGE", limit=MAX_IMPORT_BYTES)
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise AppError("IMPORT_INVALID") from e
    data = await run_in_threadpool(text_import.parse, text, filename[:300])
    if data is None:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise AppError("IMPORT_INVALID") from e
    # Importing many chats is slow, synchronous database work: keep it off the event loop.
    result = await run_in_threadpool(importing.import_data, session, data)
    await run_in_threadpool(chatlogs.sync_all, get_engine(), request.app.state.cfg.chat_logs_dir)
    return result


@router.post("/api/chats/{chat_id}/share")
def share_chat(chat_id: str, body: ShareBody, request: Request, session: SessionDep) -> dict:
    chat = chat_tree.get_chat(session, chat_id)
    return share.build(session, chat, share.ShareOptions(**body.model_dump()), request.app.state.cfg.data_dir)
