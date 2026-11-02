"""Message tree helpers. The chat shows the path from the root to chat.active_leaf_id."""

import json

from sqlalchemy import literal_column
from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import Chat, ChatTag, Correction, Message, Tag, ToolCall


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
    # rowid breaks a tie of equal timestamps: the order the versions were written in
    return list(session.exec(query.order_by(Message.created_at, literal_column("messages.rowid"))))


def latest_leaf(session: Session, msg: Message) -> Message:
    """Follow the newest child down to a leaf; used when switching to another version."""
    current = msg
    while True:
        child = session.exec(
            select(Message)
            .where(Message.parent_id == current.id)
            .order_by(col(Message.created_at).desc(), literal_column("messages.rowid").desc())
        ).first()
        if child is None:
            return current
        current = child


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
        "prompt_tokens": m.prompt_tokens,
        "completion_tokens": m.completion_tokens,
        "rating": m.rating,
        "error_code": m.error_code,
        "error_params": json.loads(m.error_params_json) if m.error_params_json else None,
        "corrections_used": m.corrections_used,
        "sources": json.loads(m.sources_json) if m.sources_json else None,
        "input_source": m.input_source,
        "memory_proposals": json.loads(m.memory_proposals) if m.memory_proposals else [],
        "followups": json.loads(m.followups_json) if m.followups_json else None,
        "skills": json.loads(m.skills_json) if m.skills_json else None,
        "pivot": json.loads(m.pivot_json) if m.pivot_json else None,
        "reasoning": m.reasoning,
        "reasoning_ms": m.reasoning_ms,
        "first_token_ms": m.first_token_ms,
        "load_ms": m.load_ms,
        "prompt_parts": json.loads(m.prompt_parts_json) if m.prompt_parts_json else None,
        "pinned": m.pinned,
        "pin_note": m.pin_note,
        "created_at": m.created_at.isoformat(),
    }
    if session is not None:
        sibs = siblings(session, m)
        d["version"] = {"index": [s.id for s in sibs].index(m.id) + 1, "count": len(sibs), "ids": [s.id for s in sibs]}
        if m.role == "user":
            d["attachments"] = _attachments(session, m.id)
        if m.role == "assistant":
            d["tool_calls"] = _tool_calls(session, m.id)
            pictures = _attachments(session, m.id)  # drawn pictures
            if pictures:
                d["attachments"] = pictures
            c = session.exec(select(Correction).where(Correction.message_id == m.id)).first()
            d["correction"] = (
                {
                    "id": c.id,
                    "corrected_answer": c.corrected_answer,
                    "kind": c.kind,
                    "note": c.note,
                    "enabled": c.enabled,
                }
                if c
                else None
            )
    return d


def chat_dict(c: Chat, tags: list[str] | None = None) -> dict:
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
        "use_corrections": c.use_corrections,
        "use_knowledge": c.use_knowledge,
        "use_web": c.use_web,
        "temporary": c.temporary,
        "agent_mode": c.agent_mode,
        "use_memory": c.use_memory,
        "use_notes": c.use_notes,
        "pivot_lang": c.pivot_lang,
        "agent_grants": json.loads(c.agent_grants_json) if c.agent_grants_json else None,
        "ai_id": c.ai_id,
        "ai_version_id": c.ai_version_id,
        "folder_id": c.folder_id,
        "summary": c.summary,
        "summary_upto_id": c.summary_upto_id,
        "parent_chat_id": c.parent_chat_id,
        "branched_from_message_id": c.branched_from_message_id,
        "tags": tags or [],
        "created_at": c.created_at.isoformat(),
        "updated_at": c.updated_at.isoformat(),
    }


def tags_by_chat(session: Session, chat_ids: list[str] | None = None) -> dict[str, list[str]]:
    query = select(ChatTag.chat_id, Tag.name).join(Tag, Tag.id == ChatTag.tag_id)  # type: ignore[arg-type]
    if chat_ids is not None:
        query = query.where(ChatTag.chat_id.in_(chat_ids))  # type: ignore[attr-defined]
    out: dict[str, list[str]] = {}
    for chat_id, name in session.exec(query.order_by(Tag.name)):
        out.setdefault(chat_id, []).append(name)
    return out


def set_tags(session: Session, chat: Chat, names: list[str]) -> None:
    """Replace the chat's tags. Names are trimmed, lower-cased and de-duplicated."""
    clean = sorted({" ".join(n.split()).lower() for n in names if n.strip()})
    for link in session.exec(select(ChatTag).where(ChatTag.chat_id == chat.id)):
        session.delete(link)
    for name in clean:
        tag = session.exec(select(Tag).where(Tag.name == name)).first()
        if tag is None:
            tag = Tag(name=name)
            session.add(tag)
            session.flush()
        session.add(ChatTag(chat_id=chat.id, tag_id=tag.id))
    prune_unused_tags(session)


def prune_unused_tags(session: Session) -> None:
    """Tags no longer used by any chat are removed."""
    session.flush()
    for tag in session.exec(select(Tag)):
        if not session.exec(select(ChatTag).where(ChatTag.tag_id == tag.id)).first():
            session.delete(tag)


def _tool_calls(session: Session, message_id: str) -> list[dict]:
    from ..agent.audit import to_dict
    from ..agent.snapshots import status_map

    query = select(ToolCall).where(ToolCall.message_id == message_id).order_by(col(ToolCall.created_at))
    rows = list(session.exec(query))
    undo = status_map(session, [r.id for r in rows])
    return [to_dict(r, undo.get(r.id)) for r in rows]


def _attachments(session: Session, message_id: str) -> list[dict]:
    from ..routers.attachments import for_messages, to_dict

    return [to_dict(a) for a in for_messages(session, [message_id]).get(message_id, [])]
