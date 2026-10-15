"""Import chats without duplicating ones that already exist.

Accepted shapes:
- this app's export: {"format": "local-llm-studio", "version": 1, "chats": [...]} or one chat
  ({"id", "messages": [...]}) - ids are kept, so re-importing skips them
- the prototype: a list of chats, or one chat file from chat_logs/ ({"id", "msgs": [...]}) -
  ids become uuid5("prototype:<old id>"), so importing the same file twice skips it too
"""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlmodel import Session, select

from ..errors import AppError
from ..models import CHAT_KINDS, MESSAGE_STATUSES, ROLES, Chat, ChatFolder, Message
from . import chat_tree, exporting

PROTOTYPE_NS = uuid.UUID("7b0f9c1e-2a4d-4e5b-9c3a-6d8e1f2a3b4c")
MAX_CHATS = 10_000
MAX_MESSAGES = 200_000


def _dt(value: Any) -> datetime:
    if isinstance(value, str) and value:
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            pass
    return datetime.now(UTC)


def _str(value: Any, limit: int = 1_000_000) -> str:
    return value[:limit] if isinstance(value, str) else ""


def _folder(session: Session, value: Any) -> str | None:
    """The chat's folder from an export: the same folder if it is here, else made again with its
    name. Anything malformed means no folder (the chat is still imported)."""
    if not isinstance(value, dict):
        return None
    folder_id, name = _str(value.get("id"), 64), " ".join(_str(value.get("name"), 80).split())
    if not folder_id or not name:
        return None
    if session.get(ChatFolder, folder_id) is None:
        session.add(ChatFolder(id=folder_id, name=name))
        session.flush()
    return folder_id


def _exists(session: Session, chat_id: str) -> bool:
    return session.get(Chat, chat_id) is not None


def _import_prototype(session: Session, c: dict) -> bool:
    old_id = _str(c.get("id"), 100)
    if not old_id or not isinstance(c.get("msgs"), list):
        raise AppError("IMPORT_INVALID")
    chat_id = uuid.uuid5(PROTOTYPE_NS, f"prototype:{old_id}").hex
    if _exists(session, chat_id):
        return False
    created = _dt(c.get("created"))
    chat = Chat(
        id=chat_id,
        title=_str(c.get("title"), 200),
        system_prompt=_str(c.get("system")),
        created_at=created,
        updated_at=created,
    )
    session.add(chat)
    session.flush()
    parent = None
    for m in c["msgs"]:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        is_error = bool(m.get("error"))
        msg = Message(
            chat_id=chat_id,
            parent_id=parent,
            role=m["role"],
            content=_str(m.get("content")),
            status="error" if is_error else "complete",
            error_code="IMPORTED_ERROR" if is_error else None,
            model=_str(m.get("model"), 200) or None,
            provider=_str(m.get("provider"), 50) or None,
            created_at=_dt(m.get("time")),
        )
        session.add(msg)
        session.flush()
        parent = msg.id
        chat.updated_at = max(chat.updated_at, msg.created_at)
    chat.active_leaf_id = parent
    if parent and not chat.title:
        chat.title = "Imported chat"
    return True


def _import_full(session: Session, c: dict) -> bool:
    chat_id = _str(c.get("id"), 64)
    messages = c.get("messages")
    if not chat_id or not isinstance(messages, list):
        raise AppError("IMPORT_INVALID")
    ids = [_str(m.get("id"), 64) for m in messages if isinstance(m, dict)]
    if _exists(session, chat_id) or (ids and session.exec(select(Message.id).where(Message.id.in_(ids))).first()):  # type: ignore[attr-defined]
        return False
    chat = Chat(
        id=chat_id,
        kind=c.get("kind") if c.get("kind") in CHAT_KINDS else "chat",
        title=_str(c.get("title"), 200),
        system_prompt=_str(c.get("system_prompt")),
        provider=_str(c.get("provider"), 50) or None,
        model=_str(c.get("model"), 200) or None,
        params_json=exporting.dumps(c["params"]) if isinstance(c.get("params"), dict) else "{}",
        pinned=bool(c.get("pinned")),
        folder_id=_folder(session, c.get("folder")),
        created_at=_dt(c.get("created_at")),
        updated_at=_dt(c.get("updated_at")),
    )
    session.add(chat)
    session.flush()
    known: set[str] = set()
    # Parents before children: sort by creation time, then keep only links to known messages.
    for m in sorted((m for m in messages if isinstance(m, dict)), key=lambda m: str(m.get("created_at", ""))):
        mid = _str(m.get("id"), 64)
        if not mid or m.get("role") not in ROLES:
            continue
        parent = m.get("parent_id") if m.get("parent_id") in known else None
        status = m.get("status") if m.get("status") in MESSAGE_STATUSES else "complete"
        session.add(
            Message(
                id=mid,
                chat_id=chat_id,
                parent_id=parent,
                role=m["role"],
                content=_str(m.get("content")),
                status="interrupted" if status == "streaming" else status,
                model=_str(m.get("model"), 200) or None,
                provider=_str(m.get("provider"), 50) or None,
                duration_ms=m.get("duration_ms") if isinstance(m.get("duration_ms"), int) else None,
                tokens_per_sec=m.get("tokens_per_sec") if isinstance(m.get("tokens_per_sec"), (int, float)) else None,
                rating=m.get("rating") if m.get("rating") in (-1, 1) else None,
                error_code=_str(m.get("error_code"), 64) or None,
                reasoning=_str(m.get("reasoning")) or None,
                reasoning_ms=m.get("reasoning_ms") if isinstance(m.get("reasoning_ms"), int) else None,
                first_token_ms=m.get("first_token_ms") if isinstance(m.get("first_token_ms"), int) else None,
                created_at=_dt(m.get("created_at")),
            )
        )
        session.flush()
        known.add(mid)
    leaf = c.get("active_leaf_id")
    chat.active_leaf_id = leaf if leaf in known else None
    if isinstance(c.get("tags"), list):
        chat_tree.set_tags(session, chat, [t for t in c["tags"] if isinstance(t, str) and len(t) <= 40])
    return True


def import_data(session: Session, data: Any) -> dict:
    if isinstance(data, dict) and data.get("format") == exporting.FORMAT:
        items, kind = data.get("chats"), "full"
    elif isinstance(data, dict) and "messages" in data:
        items, kind = [data], "full"
    elif isinstance(data, dict) and "msgs" in data:
        items, kind = [data], "prototype"
    elif isinstance(data, list):
        items, kind = data, "prototype"
    else:
        raise AppError("IMPORT_INVALID")
    if not isinstance(items, list) or len(items) > MAX_CHATS:
        raise AppError("IMPORT_INVALID")
    total = sum(len(c.get("messages") or c.get("msgs") or []) for c in items if isinstance(c, dict))
    if total > MAX_MESSAGES:
        raise AppError("IMPORT_TOO_LARGE", limit=MAX_MESSAGES)

    imported = skipped = 0
    for c in items:
        if not isinstance(c, dict):
            raise AppError("IMPORT_INVALID")
        added = _import_full(session, c) if kind == "full" else _import_prototype(session, c)
        imported += added
        skipped += not added
    session.commit()
    return {"imported": imported, "skipped": skipped}
