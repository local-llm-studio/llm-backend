"""Compare: one prompt, answered by 2-3 models.

A run is a chat with kind 'compare': one user message, and one assistant answer per model under
it (siblings sharing compare_group_id = the chat id). Answers stream one at a time over the same
SSE as chat; the page runs them in turn so timings are fair and models do not share VRAM.
"Continue as chat" uses POST /api/messages/{id}/branch.
"""

import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlmodel import col, select

from ..errors import AppError
from ..models import AgentTask, Chat, Message
from ..providers import PROVIDERS
from ..services import chat_tree
from ..services.pulls import check_model_name
from .chats import TITLE_LENGTH, _start_reply
from .deps import SessionDep

router = APIRouter()

LIST_LIMIT = 50


class Target(BaseModel):
    provider: str
    model: str


class CompareBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=100_000)
    system_prompt: str = Field(default="", max_length=100_000)
    targets: list[Target] = Field(min_length=2, max_length=3)


class RunBody(BaseModel):
    index: int = Field(ge=0, le=2)


def _targets(chat: Chat) -> list[dict]:
    return json.loads(chat.params_json or "{}").get("targets", [])


def _compare_chat(session, chat_id: str) -> Chat:
    chat = chat_tree.get_chat(session, chat_id)
    if chat.kind != "compare":
        raise AppError("CHAT_NOT_FOUND", 404, chat_id=chat_id)
    return chat


def _detail(session, chat: Chat) -> dict:
    root = session.exec(select(Message).where(Message.chat_id == chat.id, Message.role == "user")).first()
    answers = (
        list(session.exec(select(Message).where(Message.parent_id == root.id).order_by(col(Message.created_at))))
        if root
        else []
    )
    return {
        "id": chat.id,
        "title": chat.title,
        "system_prompt": chat.system_prompt,
        "targets": _targets(chat),
        "prompt": root.content if root else "",
        "prompt_message_id": root.id if root else None,
        "answers": [chat_tree.message_dict(m) for m in answers],
        "created_at": chat.created_at.isoformat(),
    }


@router.post("/api/compare")
def create_compare(body: CompareBody, session: SessionDep) -> dict:
    targets = []
    for t in body.targets:
        if t.provider not in PROVIDERS and t.provider != "llamacpp":  # llamacpp: a My AI file in the app
            raise AppError("UNKNOWN_PROVIDER", provider=t.provider)
        targets.append({"provider": t.provider, "model": check_model_name(t.model)})
    chat = Chat(
        kind="compare",
        title=" ".join(body.prompt.split())[:TITLE_LENGTH],
        system_prompt=body.system_prompt,
        provider=targets[0]["provider"],
        model=targets[0]["model"],
        params_json=json.dumps({"targets": targets}),
        use_corrections=False,  # compare the models themselves
    )
    session.add(chat)
    session.flush()
    prompt = Message(chat_id=chat.id, role="user", content=body.prompt)
    session.add(prompt)
    session.flush()
    chat.active_leaf_id = prompt.id
    session.add(chat)
    session.commit()
    return _detail(session, chat)


@router.get("/api/compare")
def list_compares(session: SessionDep) -> list[dict]:
    chats = session.exec(
        select(Chat)
        .where(Chat.kind == "compare", col(Chat.id).not_in(select(AgentTask.chat_id)))  # tasks have their own page
        .order_by(col(Chat.created_at).desc())
        .limit(LIST_LIMIT)
    )
    return [
        {"id": c.id, "title": c.title, "targets": _targets(c), "created_at": c.created_at.isoformat()} for c in chats
    ]


@router.get("/api/compare/{chat_id}")
def get_compare(chat_id: str, session: SessionDep) -> dict:
    return _detail(session, _compare_chat(session, chat_id))


@router.post("/api/compare/{chat_id}/run")
def run_target(chat_id: str, body: RunBody, request: Request, session: SessionDep) -> StreamingResponse:
    chat = _compare_chat(session, chat_id)
    targets = _targets(chat)
    if body.index >= len(targets):
        raise AppError("INVALID_PARAM", key="index")
    root = session.exec(select(Message).where(Message.chat_id == chat.id, Message.role == "user")).first()
    if root is None:
        raise AppError("CHAT_NOT_FOUND", 404, chat_id=chat_id)
    target = targets[body.index]
    return _start_reply(request, session, chat, root, (target["provider"], target["model"]))
