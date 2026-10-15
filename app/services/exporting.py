"""Export formats.

- "flat": the prototype's format (one chat, active path only), used for chat_logs/*.json and
  Markdown: {id, title, created, system, msgs: [{role, content, model, provider, time, meta}]}
- "full": this app's format with the whole message tree, used for JSON export and backup:
  {format: "local-llm-studio", version: 1, chats: [...]}
"""

import json
import re
from datetime import UTC, datetime

from sqlmodel import Session, select

from ..models import Chat, ChatFolder, Message
from . import chat_tree

FORMAT = "local-llm-studio"
VERSION = 1


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.isoformat().replace("+00:00", "Z")


def meta_line(m: Message) -> str:
    parts = [p for p in (m.provider, m.model) if p]
    if m.duration_ms is not None:
        parts.append(f"{m.duration_ms / 1000:.1f} s")
    if m.status in ("stopped", "interrupted", "error"):
        parts.append(m.status)
    return " · ".join(parts)


def flat_chat(session: Session, chat: Chat) -> dict:
    msgs = []
    for m in chat_tree.path_to(session, chat.active_leaf_id):
        if m.role not in ("user", "assistant"):
            continue
        item = {"role": m.role, "content": m.content, "time": _iso(m.created_at)}
        if m.role == "assistant":
            item.update({"model": m.model or "", "provider": m.provider or "", "meta": meta_line(m)})
            if m.status == "error":
                item["error"] = True
        msgs.append(item)
    return {
        "id": chat.id,
        "title": chat.title,
        "created": _iso(chat.created_at),
        "system": chat.system_prompt,
        "msgs": msgs,
    }


def flat_to_markdown(c: dict) -> str:
    """Same layout as the prototype's to_md()."""
    out = [f"# {c.get('title', '')}", "", f"_{c.get('created', '')}_", ""]
    if c.get("system"):
        out += ["> System prompt: " + c["system"].replace("\n", "\n> "), ""]
    for m in c.get("msgs", []):
        who = "You" if m.get("role") == "user" else f"AI ({m.get('model', '')})"
        out += [f"**{who}** — {m.get('time', '')}", "", m.get("content", ""), "", "---", ""]
    return "\n".join(out)


def full_chat(session: Session, chat: Chat) -> dict:
    messages = session.exec(select(Message).where(Message.chat_id == chat.id).order_by(Message.created_at))
    tags = chat_tree.tags_by_chat(session, [chat.id]).get(chat.id, [])
    folder = session.get(ChatFolder, chat.folder_id) if chat.folder_id else None
    return {
        **{k: v for k, v in chat_tree.chat_dict(chat, tags).items()},
        # the folder's name too, so an import can make the folder again
        "folder": {"id": folder.id, "name": folder.name} if folder else None,
        "messages": [chat_tree.message_dict(m) for m in messages],
    }


def export_all(session: Session) -> dict:
    chats = session.exec(select(Chat).order_by(Chat.created_at))
    return {
        "format": FORMAT,
        "version": VERSION,
        "exported_at": _iso(datetime.now(UTC)),
        "chats": [full_chat(session, c) for c in chats],
    }


def safe_filename(title: str, fallback: str = "chat") -> str:
    """Keeps letters (including Thai and Lao), digits, - and _; max 60 characters."""
    name = re.sub(r"[^\w฀-๿຀-໿-]+", "_", title).strip("_")[:60]
    return name or fallback


def dumps(obj: dict | list) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)
