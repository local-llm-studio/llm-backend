"""Prompt library (Phase 7 item 30).

Templates hold a system prompt and, optionally, a provider, model, model settings and tags.
Starter templates are written once by the frontend in the UI language (the server never holds
translated text): GET reports `seeded`, POST /api/templates/seed adds them the first time only.
"""

import json
from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import PromptTemplate, SettingRow, now
from ..providers import PROVIDERS
from .chats import _clean_params
from .deps import SessionDep

router = APIRouter()

FORMAT = "local-llm-studio-templates"
SEEDED_KEY = "templates.seeded"
MAX_TEMPLATES = 1000


class TemplateBody(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    system_prompt: str = Field(default="", max_length=20_000)
    provider: str | None = None
    model: str | None = Field(default=None, max_length=300)
    params: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list, max_length=10)
    use_knowledge: bool = False
    use_memory: bool = True
    agent_mode: bool = False
    pivot_lang: Literal["", "en", "th"] = ""
    purpose: Literal["", "chat", "translator", "coding", "documents", "custom"] = ""


def to_dict(t: PromptTemplate) -> dict:
    return {
        "id": t.id,
        "name": t.name,
        "system_prompt": t.system_prompt,
        "provider": t.provider,
        "model": t.model,
        "params": json.loads(t.params_json or "{}"),
        "tags": json.loads(t.tags or "[]"),
        "use_knowledge": t.use_knowledge,
        "use_memory": t.use_memory,
        "agent_mode": t.agent_mode,
        "pivot_lang": t.pivot_lang,
        "purpose": t.purpose,
        "created_at": t.created_at.isoformat(),
        "updated_at": t.updated_at.isoformat(),
    }


def _apply(t: PromptTemplate, body: TemplateBody) -> PromptTemplate:
    if body.provider is not None and body.provider not in PROVIDERS:
        raise AppError("UNKNOWN_PROVIDER", provider=body.provider)
    tags = sorted({" ".join(x.split())[:40] for x in body.tags if x.strip()})
    t.name = body.name.strip()
    t.system_prompt = body.system_prompt
    t.provider = body.provider or None
    t.model = (body.model or "").strip() or None
    t.params_json = json.dumps(_clean_params(body.params))
    t.tags = json.dumps(tags, ensure_ascii=False)
    t.use_knowledge, t.use_memory, t.agent_mode = body.use_knowledge, body.use_memory, body.agent_mode
    t.pivot_lang, t.purpose = body.pivot_lang, body.purpose
    t.updated_at = now()
    return t


def get_template(session: Session, template_id: str) -> PromptTemplate:
    t = session.get(PromptTemplate, template_id)
    if t is None:
        raise AppError("TEMPLATE_NOT_FOUND", 404, template_id=template_id)
    return t


def _seeded(session: Session) -> bool:
    row = session.get(SettingRow, SEEDED_KEY)
    return bool(row and json.loads(row.value_json))


def _add(session: Session, bodies: list[TemplateBody]) -> list[PromptTemplate]:
    count = len(session.exec(select(PromptTemplate.id)).all())
    if count + len(bodies) > MAX_TEMPLATES:
        raise AppError("TOO_MANY_TEMPLATES", limit=MAX_TEMPLATES)
    made = [_apply(PromptTemplate(name=""), b) for b in bodies]
    session.add_all(made)
    return made


@router.get("/api/templates")
def list_templates(session: SessionDep) -> dict:
    rows = session.exec(select(PromptTemplate).order_by(col(PromptTemplate.name)))
    return {"items": [to_dict(t) for t in rows], "seeded": _seeded(session)}


@router.post("/api/templates")
def create_template(body: TemplateBody, session: SessionDep) -> dict:
    [t] = _add(session, [body])
    session.commit()
    session.refresh(t)
    return to_dict(t)


@router.put("/api/templates/{template_id}")
def update_template(template_id: str, body: TemplateBody, session: SessionDep) -> dict:
    t = _apply(get_template(session, template_id), body)
    session.add(t)
    session.commit()
    session.refresh(t)
    return to_dict(t)


@router.delete("/api/templates/{template_id}")
def delete_template(template_id: str, session: SessionDep) -> dict:
    session.delete(get_template(session, template_id))
    session.commit()
    return {"deleted": template_id}


class SeedBody(BaseModel):
    items: list[TemplateBody] = Field(max_length=20)


@router.post("/api/templates/seed")
def seed(body: SeedBody, session: SessionDep) -> dict:
    """The starter templates, once. Deleting them later does not bring them back."""
    if _seeded(session):
        return {"added": 0}
    made = _add(session, body.items)
    session.merge(SettingRow(key=SEEDED_KEY, value_json="true"))
    session.commit()
    return {"added": len(made)}


@router.get("/api/templates/export")
def export_templates(session: SessionDep) -> dict:
    rows = session.exec(select(PromptTemplate).order_by(col(PromptTemplate.name)))
    items = [{k: v for k, v in to_dict(t).items() if k not in ("id", "created_at", "updated_at")} for t in rows]
    content = json.dumps({"format": FORMAT, "version": 1, "templates": items}, ensure_ascii=False, indent=2)
    return {"filename": "local-llm-studio-templates.json", "mime": "application/json", "content": content}


class ImportBody(BaseModel):
    format: str
    version: int = 1
    templates: list[dict[str, Any]] = Field(max_length=MAX_TEMPLATES)


@router.post("/api/templates/import")
def import_templates(body: ImportBody, session: SessionDep) -> dict:
    """Templates from an exported file. One with the same name and prompt as an existing one is skipped."""
    if body.format != FORMAT:
        raise AppError("IMPORT_INVALID")
    existing = {(t.name, t.system_prompt) for t in session.exec(select(PromptTemplate))}
    bodies, skipped = [], 0
    for raw in body.templates:
        try:
            item = TemplateBody(**raw)
        except ValueError as e:
            raise AppError("IMPORT_INVALID") from e
        if (item.name.strip(), item.system_prompt) in existing:
            skipped += 1
            continue
        existing.add((item.name.strip(), item.system_prompt))
        bodies.append(item)
    _add(session, bodies)
    session.commit()
    return {"imported": len(bodies), "skipped": skipped}
