"""Canvas (PHASE12.md item 96): edit a code block or an answer beside the chat, with versions.

"Ask AI to change…" sends the current text and the instruction to the chat's model, which writes
the whole new version; it becomes the next version. Every version can be opened again.
"""

import json
import re

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlmodel import col, select

from ..errors import AppError
from ..models import Canvas, now
from ..providers import get_provider
from ..services import chat_tree
from .deps import SessionDep

router = APIRouter()

MAX_TEXT = 200_000
MAX_VERSIONS = 50
REVISE_TOKENS = 8192
PROMPT = (
    "You edit a document for the user. Apply the user's instruction to the document below and reply "
    "with the whole new version only: no explanations, no notes, no Markdown fence around it unless "
    "the document itself is Markdown. Keep its language, format and everything the instruction does "
    "not ask to change."
)


class NewCanvas(BaseModel):
    chat_id: str | None = None
    title: str = Field(min_length=1, max_length=120)
    language: str = Field(default="", max_length=30)
    text: str = Field(max_length=MAX_TEXT)


class VersionBody(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    note: str = Field(default="", max_length=300)


class ReviseBody(BaseModel):
    instruction: str = Field(min_length=1, max_length=2000)


def _versions(c: Canvas) -> list[dict]:
    return json.loads(c.versions_json or "[]")


def _dict(c: Canvas) -> dict:
    return {
        "id": c.id,
        "chat_id": c.chat_id,
        "title": c.title,
        "language": c.language,
        "versions": _versions(c),
        "updated_at": c.updated_at.isoformat(),
    }


def _get(session, canvas_id: str) -> Canvas:
    c = session.get(Canvas, canvas_id)
    if c is None:
        raise AppError("CANVAS_NOT_FOUND", 404, canvas_id=canvas_id)
    return c


def _add_version(session, c: Canvas, text: str, note: str) -> dict:
    versions = _versions(c)
    if versions and versions[-1]["text"] == text:
        return _dict(c)  # nothing changed
    versions.append({"text": text, "note": note, "created_at": now().isoformat()})
    c.versions_json = json.dumps(versions[-MAX_VERSIONS:], ensure_ascii=False)
    c.updated_at = now()
    session.add(c)
    session.commit()
    session.refresh(c)
    return _dict(c)


def unfence(reply: str, language: str) -> str:
    """The new version from the model's reply: <think> and one fence around the whole reply go."""
    text = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S).strip()
    m = re.fullmatch(r"```[\w+-]*\n(.*?)\n?```", text, flags=re.S)
    if m and language not in ("md", "markdown"):
        return m.group(1)
    return text


@router.post("/api/canvases")
def create_canvas(body: NewCanvas, session: SessionDep) -> dict:
    if body.chat_id:
        chat_tree.get_chat(session, body.chat_id)  # CHAT_NOT_FOUND
    c = Canvas(chat_id=body.chat_id, title=body.title.strip(), language=body.language.strip().lower())
    return _add_version(session, c, body.text, "")


@router.get("/api/canvases/{canvas_id}")
def get_canvas(canvas_id: str, session: SessionDep) -> dict:
    return _dict(_get(session, canvas_id))


@router.get("/api/chats/{chat_id}/canvases")
def chat_canvases(chat_id: str, session: SessionDep) -> list[dict]:
    rows = session.exec(select(Canvas).where(Canvas.chat_id == chat_id).order_by(col(Canvas.updated_at).desc()))
    return [_dict(c) for c in rows]


@router.post("/api/canvases/{canvas_id}/versions")
def save_version(canvas_id: str, body: VersionBody, session: SessionDep) -> dict:
    return _add_version(session, _get(session, canvas_id), body.text, body.note.strip())


@router.post("/api/canvases/{canvas_id}/revise")
async def revise(canvas_id: str, body: ReviseBody, session: SessionDep) -> dict:
    c = _get(session, canvas_id)
    if not c.chat_id:
        raise AppError("NO_MODEL_SELECTED")
    chat = chat_tree.get_chat(session, c.chat_id)
    if not chat.provider or not chat.model:
        raise AppError("NO_MODEL_SELECTED")
    current = _versions(c)[-1]["text"] if _versions(c) else ""
    fence = c.language or ""
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": f"Instruction: {body.instruction}\n\nDocument:\n```{fence}\n{current}\n```"},
    ]
    provider = get_provider(chat.provider, session)
    reply = await provider.complete(chat.model, messages, REVISE_TOKENS)
    new = unfence(reply, c.language)
    if not new.strip():
        raise AppError("CANVAS_EMPTY_REPLY")
    return _add_version(session, c, new, body.instruction.strip())


@router.delete("/api/canvases/{canvas_id}")
def delete_canvas(canvas_id: str, session: SessionDep) -> dict:
    session.delete(_get(session, canvas_id))
    session.commit()
    return {"deleted": canvas_id}
