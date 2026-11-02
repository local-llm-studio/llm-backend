"""Long-term memory routes. Facts are created only by these routes, i.e. by
the user: typing one on the Memory page, or pressing Accept on a fact the model proposed."""

import json

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import Chat, ChatFolder, Memory, Message, now
from ..services import memory as service
from .deps import SessionDep

router = APIRouter()


class MemoryBody(BaseModel):
    text: str = Field(min_length=1, max_length=service.MAX_FACT)
    tags: list[str] = Field(default_factory=list, max_length=10)
    enabled: bool = True
    # The user saw the "looks like a secret" warning and chose Save anyway.
    confirm: bool = False
    # Accepting a proposal: the reply it came from and the text as the model proposed it.
    from_message_id: str | None = None
    proposal: str | None = None
    # with set_project: the project it belongs to (none = every chat); otherwise kept as it is
    # (a new one from a project chat's proposal belongs to that project)
    project_id: str | None = None
    set_project: bool = False


def to_dict(m: Memory) -> dict:
    return {
        "id": m.id,
        "text": m.text,
        "tags": json.loads(m.tags or "[]"),
        "enabled": m.enabled,
        "source_chat_id": m.source_chat_id,
        "project_id": m.project_id,
        "created_at": m.created_at.isoformat(),
        "updated_at": m.updated_at.isoformat(),
    }


def enabled_facts(session: Session, project_id: str | None = None) -> list[str]:
    """The facts a chat uses: everyone's, its project's own and its linked projects' (other
    projects' stay out)."""
    from .folders import links

    scope = col(Memory.project_id).is_(None)
    folder = session.get(ChatFolder, project_id) if project_id else None
    if folder is not None:
        scope = scope | col(Memory.project_id).in_([folder.id, *links(folder)])
    rows = session.exec(select(Memory).where(Memory.enabled, scope).order_by(col(Memory.updated_at).desc()))
    return [m.text for m in rows]


def _project_of(session: Session, body: MemoryBody) -> str | None:
    if body.project_id and session.get(ChatFolder, body.project_id) is None:
        raise AppError("FOLDER_NOT_FOUND", 404, folder_id=body.project_id)
    return body.project_id


def _check(body: MemoryBody) -> str:
    text = " ".join(body.text.split())
    reasons = service.looks_secret(text)
    if reasons and not body.confirm:
        raise AppError("MEMORY_LOOKS_SECRET", 409, reasons=reasons)
    return text


def _drop_proposal(session: Session, message_id: str, proposal: str) -> Message:
    msg = session.get(Message, message_id)
    if msg is None:
        raise AppError("MESSAGE_NOT_FOUND", 404, message_id=message_id)
    left = [p for p in json.loads(msg.memory_proposals or "[]") if p != proposal]
    msg.memory_proposals = json.dumps(left, ensure_ascii=False) if left else None
    session.add(msg)
    return msg


def _tags(tags: list[str]) -> str:
    return json.dumps(sorted({" ".join(t.split())[:40] for t in tags if t.strip()}), ensure_ascii=False)


@router.get("/api/memories")
def list_memories(session: SessionDep, q: str = "") -> list[dict]:
    rows = session.exec(select(Memory).order_by(col(Memory.updated_at).desc()))
    q = q.strip().lower()
    return [to_dict(m) for m in rows if not q or q in m.text.lower() or q in m.tags.lower()]


@router.post("/api/memories")
def create_memory(body: MemoryBody, session: SessionDep) -> dict:
    text = _check(body)
    source, project = None, None
    if body.from_message_id:
        msg = _drop_proposal(session, body.from_message_id, body.proposal or body.text)
        chat = session.get(Chat, msg.chat_id)
        source = chat.id if chat else None
        project = chat.folder_id if chat else None  # learnt in a project: that project's memory
    if body.set_project:
        project = _project_of(session, body)
    m = Memory(text=text, tags=_tags(body.tags), enabled=body.enabled, source_chat_id=source, project_id=project)
    session.add(m)
    session.commit()
    session.refresh(m)
    return to_dict(m)


@router.put("/api/memories/{memory_id}")
def update_memory(memory_id: str, body: MemoryBody, session: SessionDep) -> dict:
    m = session.get(Memory, memory_id)
    if m is None:
        raise AppError("MEMORY_NOT_FOUND", 404, memory_id=memory_id)
    m.text, m.tags, m.enabled, m.updated_at = _check(body), _tags(body.tags), body.enabled, now()
    if body.set_project:
        m.project_id = _project_of(session, body)
    session.add(m)
    session.commit()
    session.refresh(m)
    return to_dict(m)


@router.delete("/api/memories/{memory_id}")
def delete_memory(memory_id: str, session: SessionDep) -> dict:
    m = session.get(Memory, memory_id)
    if m is None:
        raise AppError("MEMORY_NOT_FOUND", 404, memory_id=memory_id)
    session.delete(m)
    session.commit()
    return {"deleted": memory_id}


class DismissBody(BaseModel):
    proposal: str


@router.post("/api/messages/{message_id}/memory-proposals/dismiss")
def dismiss_proposal(message_id: str, body: DismissBody, session: SessionDep) -> dict:
    """Reject a fact the model proposed: it is dropped, nothing is saved."""
    msg = _drop_proposal(session, message_id, body.proposal)
    session.commit()
    return {"message_id": msg.id, "memory_proposals": json.loads(msg.memory_proposals or "[]")}
