"""Skills and plugins (PHASE13.md items 101-102; threat model T-19).

Customize › Skills and › Plugins: what is installed ("Yours"), the built-in catalog ("Discover")
and imports from files. Imports are parsed first (`dry_run`) so the user sees every skill in full
before anything is saved. Nothing in a skill or plugin runs.
"""

import json

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlmodel import Session, col, func, select

from ..errors import AppError
from ..models import Plugin, Prompt, Skill, now
from ..services import skill_catalog as catalog
from ..services import skills as service
from . import prompts as prompts_router
from .deps import SessionDep

router = APIRouter()


class SkillBody(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=service.MAX_DESCRIPTION)
    body: str = Field(min_length=1, max_length=service.MAX_BODY)


class Toggle(BaseModel):
    enabled: bool


# ---- shared -------------------------------------------------------------------------------


def enabled_skills(session: Session) -> list[Skill]:
    """Skills the chat may use: switched on, and their plugin (if any) switched on."""
    off = {p.id for p in session.exec(select(Plugin).where(Plugin.enabled == False))}  # noqa: E712
    rows = session.exec(select(Skill).where(Skill.enabled == True).order_by(Skill.name))  # noqa: E712
    return [s for s in rows if s.plugin_id not in off]


def _skill_dict(s: Skill, plugins: dict[str, Plugin]) -> dict:
    p = plugins.get(s.plugin_id or "")
    return {
        "id": s.id,
        "name": s.name,
        "description": s.description,
        "body": s.body,
        "enabled": s.enabled,
        "source": s.source,
        "plugin": {"id": p.id, "name": p.name, "enabled": p.enabled} if p else None,
        "updated_at": s.updated_at.isoformat(),
    }


def _plugins(session: Session) -> dict[str, Plugin]:
    return {p.id: p for p in session.exec(select(Plugin))}


def _get_skill(session: Session, skill_id: str) -> Skill:
    s = session.get(Skill, skill_id)
    if s is None:
        raise AppError("SKILL_NOT_FOUND", 404, skill_id=skill_id)
    return s


def _taken(session: Session, name: str, but: str | None = None) -> bool:
    q = select(Skill).where(Skill.name == name)
    return any(s.id != but for s in session.exec(q))


def _room(session: Session, adding: int) -> None:
    if session.exec(select(func.count()).select_from(Skill)).one() + adding > service.MAX_SKILLS:
        raise AppError("SKILLS_FULL", 409, limit=service.MAX_SKILLS)


def _name(raw: str) -> str:
    name = service.slug(raw)
    if not service.NAME.match(name or ""):
        raise AppError("SKILL_INVALID", 400, reason="skill_name")
    return name


async def _upload(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > service.MAX_UPLOAD:
            raise AppError("SKILL_FILE_TOO_LARGE", 413, limit_mb=service.MAX_UPLOAD // (1024 * 1024))
    if not data:
        raise AppError("SKILL_FILE_INVALID", 400, reason="file_empty")
    return bytes(data)


def _preview(s: service.SkillText, session: Session) -> dict:
    return {
        "name": s.name,
        "description": s.description,
        "body": service.full_body(s),
        "exists": _taken(session, s.name),
    }


# ---- skills -------------------------------------------------------------------------------


@router.get("/api/skills")
def list_skills(session: SessionDep) -> list[dict]:
    plugins = _plugins(session)
    return [_skill_dict(s, plugins) for s in session.exec(select(Skill).order_by(Skill.name))]


@router.get("/api/skills/catalog")
def skill_catalog(session: SessionDep) -> list[dict]:
    have = {s.name for s in session.exec(select(Skill))}
    return [
        {
            "name": s.name,
            "description": s.description,
            "body": s.body,
            "category": s.category,
            "installed": s.name in have,
        }
        for s in catalog.SKILLS
    ]


@router.post("/api/skills/catalog/{name}")
def add_catalog_skill(name: str, session: SessionDep) -> dict:
    c = catalog.SKILL_BY_NAME.get(name)
    if c is None:
        raise AppError("SKILL_NOT_FOUND", 404, skill_id=name)
    if _taken(session, name):
        raise AppError("SKILL_EXISTS", 409, name=name)
    _room(session, 1)
    s = Skill(name=c.name, description=c.description, body=c.body, source="catalog")
    session.add(s)
    session.commit()
    session.refresh(s)
    return _skill_dict(s, {})


@router.post("/api/skills")
def create_skill(body: SkillBody, session: SessionDep) -> dict:
    name = _name(body.name)
    if _taken(session, name):
        raise AppError("SKILL_EXISTS", 409, name=name)
    _room(session, 1)
    s = Skill(name=name, description=" ".join(body.description.split()), body=body.body.strip(), source="user")
    session.add(s)
    session.commit()
    session.refresh(s)
    return _skill_dict(s, {})


@router.put("/api/skills/{skill_id}")
def update_skill(skill_id: str, body: SkillBody, session: SessionDep) -> dict:
    s = _get_skill(session, skill_id)
    name = _name(body.name)
    if _taken(session, name, but=s.id):
        raise AppError("SKILL_EXISTS", 409, name=name)
    s.name, s.description, s.body = name, " ".join(body.description.split()), body.body.strip()
    s.updated_at = now()
    session.add(s)
    session.commit()
    session.refresh(s)
    return _skill_dict(s, _plugins(session))


@router.patch("/api/skills/{skill_id}")
def toggle_skill(skill_id: str, body: Toggle, session: SessionDep) -> dict:
    s = _get_skill(session, skill_id)
    s.enabled = body.enabled
    session.add(s)
    session.commit()
    session.refresh(s)
    return _skill_dict(s, _plugins(session))


@router.delete("/api/skills/{skill_id}")
def delete_skill(skill_id: str, session: SessionDep) -> dict:
    s = _get_skill(session, skill_id)
    if s.plugin_id:
        raise AppError("SKILL_IN_PLUGIN", 409, name=s.name)  # switch it off, or remove the plugin
    session.delete(s)
    session.commit()
    return {"deleted": skill_id}


@router.post("/api/skills/import")
async def import_skills(request: Request, session: SessionDep, filename: str = "", dry_run: bool = False) -> dict:
    found, ignored = service.skills_from_upload(filename, await _upload(request))
    names = [s.name for s in found]
    if len(set(names)) != len(names):
        raise AppError("SKILL_FILE_INVALID", 400, reason="duplicate_skill")
    preview = {"skills": [_preview(s, session) for s in found], "ignored": ignored}
    if dry_run:
        return preview
    clash = next((s.name for s in found if _taken(session, s.name)), None)
    if clash:
        raise AppError("SKILL_EXISTS", 409, name=clash)
    _room(session, len(found))
    for s in found:
        session.add(Skill(name=s.name, description=s.description, body=service.full_body(s), source="import"))
    session.commit()
    return {**preview, "added": names}


# ---- plugins ------------------------------------------------------------------------------


def _get_plugin(session: Session, plugin_id: str) -> Plugin:
    p = session.get(Plugin, plugin_id)
    if p is None:
        raise AppError("PLUGIN_NOT_FOUND", 404, plugin_id=plugin_id)
    return p


def _plugin_dict(p: Plugin, session: Session) -> dict:
    skills = session.exec(select(Skill).where(Skill.plugin_id == p.id).order_by(Skill.name)).all()
    prompts = session.exec(select(Prompt).where(Prompt.plugin_id == p.id).order_by(Prompt.title)).all()
    return {
        "id": p.id,
        "slug": p.slug,
        "name": p.name,
        "description": p.description,
        "version": p.version,
        "source": p.source,
        "requires": json.loads(p.requires_json or "[]"),
        "enabled": p.enabled,
        "skills": [{"id": s.id, "name": s.name, "description": s.description, "enabled": s.enabled} for s in skills],
        "prompts": [{"id": x.id, "title": x.title} for x in prompts],
        "created_at": p.created_at.isoformat(),
    }


def _install(
    session: Session,
    *,
    slug: str,
    name: str,
    description: str,
    version: str,
    source: str,
    requires: list[str],
    skills: list[tuple[str, str, str]],
    prompts: list[tuple[str, str]],
) -> dict:
    """Add the plugin with its skills and prompts. A skill whose name is already installed is
    not added twice (the one there is used)."""
    if session.exec(select(Plugin).where(Plugin.slug == slug)).first():
        raise AppError("PLUGIN_EXISTS", 409, name=name)
    new = [s for s in skills if not _taken(session, s[0])]
    _room(session, len(new))
    count = session.exec(select(func.count()).select_from(Prompt)).one()
    if count + len(prompts) > prompts_router.MAX_PROMPTS:
        raise AppError("PROMPTS_FULL", 409, limit=prompts_router.MAX_PROMPTS)
    p = Plugin(
        slug=slug,
        name=name,
        description=description,
        version=version,
        source=source,
        requires_json=json.dumps(requires),
    )
    session.add(p)
    session.flush()
    for skill_name, skill_description, body in new:
        session.add(Skill(name=skill_name, description=skill_description, body=body, source="plugin", plugin_id=p.id))
    for title, text in prompts:
        session.add(Prompt(title=title, text=text, plugin_id=p.id))
    session.commit()
    session.refresh(p)
    return _plugin_dict(p, session)


@router.get("/api/plugins")
def list_plugins(session: SessionDep) -> list[dict]:
    return [_plugin_dict(p, session) for p in session.exec(select(Plugin).order_by(col(Plugin.created_at)))]


@router.get("/api/plugins/catalog")
def plugin_catalog(session: SessionDep) -> list[dict]:
    have = {p.slug for p in session.exec(select(Plugin))}
    return [
        {
            "slug": p.slug,
            "name": p.name,
            "description": p.description,
            "skills": [{"name": n, "description": catalog.SKILL_BY_NAME[n].description} for n in p.skills],
            "prompts": [t for t, _ in p.prompts],
            "requires": list(p.requires),
            "color": p.color,
            "featured": p.featured,
            "installed": p.slug in have,
        }
        for p in catalog.PLUGINS
    ]


@router.post("/api/plugins/catalog/{slug}")
def add_catalog_plugin(slug: str, session: SessionDep) -> dict:
    c = catalog.PLUGIN_BY_SLUG.get(slug)
    if c is None:
        raise AppError("PLUGIN_NOT_FOUND", 404, plugin_id=slug)
    skills = [(n, catalog.SKILL_BY_NAME[n].description, catalog.SKILL_BY_NAME[n].body) for n in c.skills]
    return _install(
        session,
        slug=c.slug,
        name=c.name,
        description=c.description,
        version="",
        source="catalog",
        requires=list(c.requires),
        skills=skills,
        prompts=list(c.prompts),
    )


@router.post("/api/plugins/import")
async def import_plugin(request: Request, session: SessionDep, filename: str = "", dry_run: bool = False) -> dict:
    found = service.plugin_from_upload(filename, await _upload(request))
    slug = f"import-{service.slug(found.name)}"
    preview = {
        "name": found.name,
        "description": found.description,
        "version": found.version,
        "skills": [_preview(s, session) for s in found.skills],
        "prompts": [{"title": t, "text": x} for t, x in found.prompts],
        "ignored": found.ignored,
        "exists": session.exec(select(Plugin).where(Plugin.slug == slug)).first() is not None,
    }
    if dry_run:
        return preview
    return _install(
        session,
        slug=slug,
        name=found.name,
        description=found.description,
        version=found.version,
        source="import",
        requires=[],
        skills=[(s.name, s.description, service.full_body(s)) for s in found.skills],
        prompts=found.prompts,
    )


@router.patch("/api/plugins/{plugin_id}")
def toggle_plugin(plugin_id: str, body: Toggle, session: SessionDep) -> dict:
    p = _get_plugin(session, plugin_id)
    p.enabled = body.enabled
    session.add(p)
    session.commit()
    session.refresh(p)
    return _plugin_dict(p, session)


@router.delete("/api/plugins/{plugin_id}")
def delete_plugin(plugin_id: str, session: SessionDep) -> dict:
    """Removes the plugin and the skills and prompts it added."""
    p = _get_plugin(session, plugin_id)
    for s in session.exec(select(Skill).where(Skill.plugin_id == p.id)):
        session.delete(s)
    for x in session.exec(select(Prompt).where(Prompt.plugin_id == p.id)):
        session.delete(x)
    session.flush()
    session.delete(p)
    session.commit()
    return {"deleted": plugin_id}
