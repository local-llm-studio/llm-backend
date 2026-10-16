"""Prompt library (PHASE12.md item 95): saved prompts, picked with "/" in the message box."""

from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator
from sqlmodel import func, select

from ..errors import AppError
from ..models import Plugin, Prompt, now
from .deps import SessionDep

router = APIRouter()

MAX_PROMPTS = 500


class PromptBody(BaseModel):
    title: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=8000)

    @field_validator("title", "text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("empty")
        return v.strip()


def _dict(p: Prompt) -> dict:
    return {"id": p.id, "title": p.title, "text": p.text, "plugin_id": p.plugin_id, "updated_at": _iso(p.updated_at)}


def _iso(d: datetime) -> str:
    return d.isoformat()


def _get(session, prompt_id: str) -> Prompt:
    p = session.get(Prompt, prompt_id)
    if p is None:
        raise AppError("PROMPT_NOT_FOUND", 404, prompt_id=prompt_id)
    return p


@router.get("/api/prompts")
def list_prompts(session: SessionDep) -> list[dict]:
    # Phase 13: prompts of a plugin that is switched off are hidden
    off = {p.id for p in session.exec(select(Plugin).where(Plugin.enabled == False))}  # noqa: E712
    rows = session.exec(select(Prompt).order_by(func.lower(Prompt.title)))
    return [_dict(p) for p in rows if p.plugin_id not in off]


@router.post("/api/prompts")
def create_prompt(body: PromptBody, session: SessionDep) -> dict:
    if session.exec(select(func.count()).select_from(Prompt)).one() >= MAX_PROMPTS:
        raise AppError("PROMPTS_FULL", 409, limit=MAX_PROMPTS)
    p = Prompt(title=body.title, text=body.text)
    session.add(p)
    session.commit()
    session.refresh(p)
    return _dict(p)


@router.put("/api/prompts/{prompt_id}")
def update_prompt(prompt_id: str, body: PromptBody, session: SessionDep) -> dict:
    p = _get(session, prompt_id)
    p.title, p.text, p.updated_at = body.title, body.text, now()
    session.add(p)
    session.commit()
    session.refresh(p)
    return _dict(p)


@router.delete("/api/prompts/{prompt_id}")
def delete_prompt(prompt_id: str, session: SessionDep) -> dict:
    session.delete(_get(session, prompt_id))
    session.commit()
    return {"deleted": prompt_id}
