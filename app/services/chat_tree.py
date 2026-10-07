"""Message tree helpers. The chat shows the path from the root to chat.active_leaf_id."""

import json

from sqlmodel import Session, select

from ..errors import AppError
from ..models import Chat, Message


def get_chat(session: Session, chat_id: str) -> Chat:
    chat = session.get(Chat, chat_id)
    if not chat:
        raise AppError("CHAT_NOT_FOUND", 404, chat_id=chat_id)
    return chat


def get_message(session: Session, message_id: str) -> Message:
    msg = session.get(Message, message_id)
    if not msg:
        raise AppError("MESSAGE_NOT_FOUND", 404, message_id=message_id)
    return msg


def path_to(session: Session, leaf_id: str | None) -> list[Message]:
    """Messages from the root down to leaf_id (inclusive)."""
    path: list[Message] = []
    current = session.get(Message, leaf_id) if leaf_id else None
    while current:
        path.append(current)
        current = session.get(Message, current.parent_id) if current.parent_id else None
    return list(reversed(path))


def siblings(session: Session, msg: Message) -> list[Message]:
    """All versions that share msg's parent, oldest first."""
    query = select(Message).where(Message.chat_id == msg.chat_id)
    query = (
        query.where(Message.parent_id == msg.parent_id) if msg.parent_id else query.where(Message.parent_id.is_(None))
    )  # type: ignore[union-attr]
    return list(session.exec(query.order_by(Message.created_at)))


def history_for_model(chat: Chat, path: list[Message]) -> list[dict]:
    """Messages sent to the provider: system prompt, then the path. Failed or empty replies are skipped."""
    out = [{"role": "system", "content": chat.system_prompt}] if chat.system_prompt.strip() else []
    for m in path:
        if m.role not in ("user", "assistant") or m.status == "error" or not m.content:
            continue
        out.append({"role": m.role, "content": m.content})
    return out


def message_dict(m: Message, session: Session | None = None) -> dict:
    d = {
        "id": m.id,
        "chat_id": m.chat_id,
        "parent_id": m.parent_id,
        "role": m.role,
        "content": m.content,
        "status": m.status,
        "model": m.model,
        "provider": m.provider,
        "duration_ms": m.duration_ms,
        "tokens_per_sec": m.tokens_per_sec,
        "rating": m.rating,
        "error_code": m.error_code,
        "created_at": m.created_at.isoformat(),
    }
    if session is not None:
        sibs = siblings(session, m)
        d["version"] = {"index": [s.id for s in sibs].index(m.id) + 1, "count": len(sibs), "ids": [s.id for s in sibs]}
    return d


def chat_dict(c: Chat) -> dict:
    return {
        "id": c.id,
        "kind": c.kind,
        "title": c.title,
        "system_prompt": c.system_prompt,
        "provider": c.provider,
        "model": c.model,
        "params": json.loads(c.params_json or "{}"),
        "active_leaf_id": c.active_leaf_id,
        "pinned": c.pinned,
        "created_at": c.created_at.isoformat(),
        "updated_at": c.updated_at.isoformat(),
    }
