"""Chats and messages: create, read, update, send (SSE), regenerate (SSE) and stop."""

import json
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlmodel import Session, col, select

from ..db import get_engine
from ..errors import AppError
from ..models import Chat, Message, now
from ..providers import PROVIDERS, get_provider
from ..providers.base import ChatParams
from ..services import chat_tree, chatlogs, corrections
from ..services import search as search_service
from ..services.streaming import request_stop, stream_reply
from . import settings as settings_router
from .deps import SessionDep

router = APIRouter()

TITLE_LENGTH = 40


class ChatPatch(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    system_prompt: str | None = None
    provider: str | None = None
    model: str | None = None
    params: dict[str, Any] | None = None
    pinned: bool | None = None
    use_corrections: bool | None = None
    active_leaf_id: str | None = None


class NewMessage(BaseModel):
    content: str = Field(min_length=1)
    parent_id: str | None = None  # default: the chat's active leaf


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rules = {"temperature": (float, 0.0, 2.0), "max_tokens": (int, 1, 1_000_000), "num_ctx": (int, 256, 10_000_000)}
    for key, value in params.items():
        if key not in rules:
            raise AppError("INVALID_PARAM", key=key)
        if value is None:
            continue
        kind, lo, hi = rules[key]
        try:
            value = kind(value)
        except (TypeError, ValueError) as e:
            raise AppError("INVALID_PARAM", key=key) from e
        if not lo <= value <= hi:
            raise AppError("INVALID_PARAM", key=key)
        out[key] = value
    return out


class TagsBody(BaseModel):
    names: list[str] = Field(max_length=50)


def chat_detail(session: Session, chat: Chat) -> dict:
    path = chat_tree.path_to(session, chat.active_leaf_id)
    tags = chat_tree.tags_by_chat(session, [chat.id]).get(chat.id, [])
    parent = session.get(Chat, chat.parent_chat_id) if chat.parent_chat_id else None
    return {
        **chat_tree.chat_dict(chat, tags),
        "parent_chat_title": parent.title if parent else None,
        "messages": [chat_tree.message_dict(m, session) for m in path],
    }


@router.get("/api/chats")
def list_chats(session: SessionDep) -> list[dict]:
    # Compare runs have their own page.
    query = select(Chat).where(Chat.kind == "chat")
    chats = list(session.exec(query.order_by(col(Chat.pinned).desc(), col(Chat.updated_at).desc())))
    tags = chat_tree.tags_by_chat(session)
    return [chat_tree.chat_dict(c, tags.get(c.id)) for c in chats]


@router.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, request: Request, session: SessionDep) -> dict:
    chat = chat_tree.get_chat(session, chat_id)
    # Messages, tags links and tool calls go with it (ON DELETE CASCADE).
    chat.active_leaf_id = None
    session.add(chat)
    session.flush()
    session.delete(chat)
    chat_tree.prune_unused_tags(session)
    session.commit()
    # The chat_logs copies go too, even when saving to files is switched off.
    chatlogs.remove(_logs(request), chat_id)
    return {"deleted": chat_id}


@router.get("/api/search")
def search(q: str, session: SessionDep) -> list[dict]:
    return search_service.search(session, q[:200])


@router.get("/api/tags")
def list_tags(session: SessionDep) -> list[str]:
    return sorted({n for names in chat_tree.tags_by_chat(session).values() for n in names})


@router.put("/api/chats/{chat_id}/tags")
def put_tags(chat_id: str, body: TagsBody, session: SessionDep) -> dict:
    chat = chat_tree.get_chat(session, chat_id)
    if any(len(n) > 40 for n in body.names):
        raise AppError("INVALID_TAG")
    chat_tree.set_tags(session, chat, body.names)
    session.commit()
    return chat_detail(session, chat)


@router.post("/api/chats")
def create_chat(session: SessionDep) -> dict:
    """New chats inherit the last system prompt, provider and model used."""
    s = settings_router.read_all(session)
    chat = Chat(
        system_prompt=s["chat.last_system_prompt"],
        provider=s["chat.last_provider"] or "ollama",
        model=s["chat.last_model"] or None,
    )
    session.add(chat)
    session.commit()
    session.refresh(chat)
    return chat_detail(session, chat)


@router.get("/api/chats/{chat_id}")
def get_chat(chat_id: str, session: SessionDep) -> dict:
    return chat_detail(session, chat_tree.get_chat(session, chat_id))


@router.patch("/api/chats/{chat_id}")
def update_chat(chat_id: str, patch: ChatPatch, request: Request, session: SessionDep) -> dict:
    chat = chat_tree.get_chat(session, chat_id)
    changes = patch.model_dump(exclude_unset=True)
    if "provider" in changes and changes["provider"] not in PROVIDERS:
        raise AppError("UNKNOWN_PROVIDER", provider=changes["provider"] or "")
    if "params" in changes:
        chat.params_json = json.dumps(_clean_params(changes.pop("params") or {}))
    if changes.get("active_leaf_id"):
        leaf = chat_tree.get_message(session, changes["active_leaf_id"])
        if leaf.chat_id != chat.id:
            raise AppError("MESSAGE_NOT_FOUND", 404, message_id=leaf.id)
    for key, value in changes.items():
        setattr(chat, key, value)
    chat.updated_at = now()
    session.add(chat)
    session.commit()
    # Remember the last choices so the next new chat starts with them.
    remembered = {
        f"chat.last_{k}": changes[k] for k in ("system_prompt", "provider", "model") if changes.get(k) is not None
    }
    if remembered:
        settings_router.write(session, remembered, request.app.state.cfg.host_allowlist)
    session.refresh(chat)
    _sync_files(request, chat.id)
    return chat_detail(session, chat)


def _logs(request: Request):
    return request.app.state.cfg.chat_logs_dir


def _sync_files(request: Request, chat_id: str) -> None:
    chatlogs.sync(get_engine(), _logs(request), chat_id)


def _start_reply(
    request: Request,
    session: Session,
    chat: Chat,
    parent: Message,
    target: tuple[str, str] | None = None,
) -> StreamingResponse:
    """Create the assistant message under `parent` and stream the provider's reply into it.

    `target` (provider, model) overrides the chat's own choice; Compare uses it.
    """
    provider_name, model = target or (chat.provider, chat.model)
    if not provider_name or not model:
        raise AppError("NO_MODEL_SELECTED")
    provider = get_provider(provider_name, session)
    history = chat_tree.history_for_model(chat, chat_tree.path_to(session, parent.id))
    # Corrected answers to similar questions go into the system prompt (Review page).
    matches = corrections.find_matches(session, parent.content) if chat.use_corrections else []
    history = corrections.with_examples(history, matches)
    reply = Message(
        chat_id=chat.id,
        parent_id=parent.id,
        role="assistant",
        status="streaming",
        provider=provider_name,
        model=model,
        corrections_used=len(matches) or None,
        compare_group_id=chat.id if chat.kind == "compare" else None,
    )
    session.add(reply)
    session.flush()
    chat.active_leaf_id = reply.id
    chat.updated_at = now()
    session.add(chat)
    session.commit()
    session.refresh(reply)
    session.refresh(parent)
    start = {
        "user_message": chat_tree.message_dict(parent, session),
        "assistant_message": chat_tree.message_dict(reply, session),
    }
    params = ChatParams.from_dict(json.loads(chat.params_json or "{}"))
    if not provider.capabilities().context_per_request:
        params.num_ctx = None
    chat_id = chat.id
    gen = stream_reply(
        get_engine(),
        provider,
        model,
        history,
        params,
        reply.id,
        start,
        on_finish=lambda: _sync_files(request, chat_id),
    )
    return StreamingResponse(gen, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/api/chats/{chat_id}/messages")
def send_message(chat_id: str, body: NewMessage, request: Request, session: SessionDep) -> StreamingResponse:
    chat = chat_tree.get_chat(session, chat_id)
    if not chat.provider or not chat.model:
        raise AppError("NO_MODEL_SELECTED")
    parent_id = body.parent_id if body.parent_id is not None else chat.active_leaf_id
    if parent_id and chat_tree.get_message(session, parent_id).chat_id != chat.id:
        raise AppError("MESSAGE_NOT_FOUND", 404, message_id=parent_id)
    user = Message(chat_id=chat.id, parent_id=parent_id, role="user", content=body.content)
    session.add(user)
    if not chat.title:
        chat.title = " ".join(body.content.split())[:TITLE_LENGTH]
    session.flush()
    return _start_reply(request, session, chat, user)


@router.post("/api/messages/{message_id}/regenerate")
def regenerate(message_id: str, request: Request, session: SessionDep) -> StreamingResponse:
    """New version of an assistant reply: a sibling under the same user message."""
    msg = chat_tree.get_message(session, message_id)
    if msg.role != "assistant" or not msg.parent_id:
        raise AppError("CANNOT_REGENERATE", message_id=message_id)
    chat = chat_tree.get_chat(session, msg.chat_id)
    return _start_reply(request, session, chat, chat_tree.get_message(session, msg.parent_id))


class EditBody(BaseModel):
    content: str = Field(min_length=1)


@router.post("/api/messages/{message_id}/edit")
def edit_and_resend(message_id: str, body: EditBody, request: Request, session: SessionDep) -> StreamingResponse:
    """New version of a user message: a sibling under the same parent, then a fresh reply."""
    original = chat_tree.get_message(session, message_id)
    if original.role != "user":
        raise AppError("CANNOT_EDIT", message_id=message_id)
    chat = chat_tree.get_chat(session, original.chat_id)
    if not chat.provider or not chat.model:
        raise AppError("NO_MODEL_SELECTED")
    edited = Message(chat_id=chat.id, parent_id=original.parent_id, role="user", content=body.content)
    session.add(edited)
    session.flush()
    return _start_reply(request, session, chat, edited)


@router.post("/api/messages/{message_id}/activate")
def activate(message_id: str, request: Request, session: SessionDep) -> dict:
    """Show this version: the chat follows its newest branch down to a leaf."""
    msg = chat_tree.get_message(session, message_id)
    chat = chat_tree.get_chat(session, msg.chat_id)
    chat.active_leaf_id = chat_tree.latest_leaf(session, msg).id
    session.add(chat)
    session.commit()
    _sync_files(request, chat.id)
    return chat_detail(session, chat)


@router.post("/api/messages/{message_id}/stop")
def stop(message_id: str) -> dict:
    return {"stopped": request_stop(message_id)}


@router.post("/api/messages/{message_id}/branch")
def branch(message_id: str, request: Request, session: SessionDep) -> dict:
    """New chat holding a copy of the conversation up to this message (Compare uses it too)."""
    msg = chat_tree.get_message(session, message_id)
    source = chat_tree.get_chat(session, msg.chat_id)
    path = chat_tree.path_to(session, msg.id)
    if any(m.status == "streaming" for m in path):
        raise AppError("CANNOT_BRANCH", message_id=message_id)
    compare = source.kind == "compare"
    chat = Chat(
        title=source.title,
        system_prompt=source.system_prompt,
        # A Compare answer continues with the model that wrote it.
        provider=msg.provider if compare and msg.provider else source.provider,
        model=msg.model if compare and msg.model else source.model,
        # Compare keeps its model list in params; a normal chat only has model settings.
        params_json=json.dumps({k: v for k, v in json.loads(source.params_json or "{}").items() if k != "targets"}),
        use_corrections=True if compare else source.use_corrections,
        parent_chat_id=source.id,
        branched_from_message_id=msg.id,
    )
    session.add(chat)
    session.flush()
    parent_id = None
    for m in path:
        copy = Message(
            chat_id=chat.id,
            parent_id=parent_id,
            **{k: getattr(m, k) for k in BRANCH_COPY_FIELDS},
        )
        session.add(copy)
        session.flush()
        parent_id = copy.id
    chat.active_leaf_id = parent_id
    session.add(chat)
    session.commit()
    session.refresh(chat)
    _sync_files(request, chat.id)
    return chat_detail(session, chat)


BRANCH_COPY_FIELDS = (
    "role",
    "content",
    "status",
    "model",
    "provider",
    "duration_ms",
    "tokens_per_sec",
    "prompt_tokens",
    "completion_tokens",
    "rating",
    "error_code",
    "corrections_used",
    "created_at",
)
