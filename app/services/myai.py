"""My AI (PHASE9.md): the user's own models, each with its own folder and immutable versions.

Folder rules (security):
- One root: setting `myai.folder`, else LM Studio's models folder + /my-ai (LM Studio lists the
  .gguf files it finds there, so a trained model shows up without copying), else DATA_DIR/ais.
- Each AI gets <root>/<slug>; the slug is ASCII letters, digits and '-' plus part of its id, so
  Lao / Thai names never become Windows paths.
- Files are only written inside that folder, and a folder is deleted only if its ai.json names
  the same AI. Nothing from a folder is ever run.
- The folders are not added to the Agent's allowed folders.
"""

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from sqlmodel import Session, col, func, select

from .. import system
from ..agent import admin as agent_admin
from ..agent import config as agent_config
from ..agent import policy as agent_policy
from ..errors import AppError
from ..models import AIProfile, AIVersion, Chat, now

MANIFEST = "ai.json"
MANIFEST_FORMAT = "local-llm-studio.ai/1"
SUBDIRS = ("datasets", "eval", "training", "versions", "notes")
# What a version snapshot holds (what a chat gets from the AI).
CONFIG_FIELDS = (
    "method",
    "base_provider",
    "base_model",
    "teacher_provider",
    "teacher_model",
    "system_prompt",
    "params_json",
    "use_knowledge",
    "use_memory",
    "agent_mode",
    "pivot_lang",
)
TRAINED_KINDS = ("adapter", "merged")


def default_root(data_dir: Path) -> Path:
    lmstudio = system._lmstudio_folder()
    return lmstudio / "my-ai" if lmstudio.is_dir() else data_dir / "ais"


def root(values: dict[str, Any], data_dir: Path) -> Path:
    folder = values.get("myai.folder") or ""
    return Path(folder) if folder else default_root(data_dir)


def make_slug(name: str, ai_id: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32].strip("-")
    return f"{base or 'ai'}-{ai_id[:8]}"


def _inside(base: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
    except ValueError:
        return False
    return path.resolve() != base.resolve()


def create_folder(root_dir: Path, slug: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]{1,48}", slug):
        raise AppError("PROFILE_INVALID", field="slug")
    folder = root_dir / slug
    if not _inside(root_dir, folder):
        raise AppError("MYAI_FOLDER_INVALID", path=str(folder))
    try:
        for sub in SUBDIRS:
            (folder / sub).mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise AppError("MYAI_FOLDER_INVALID", path=str(folder)) from e
    return folder


def file_in(profile: AIProfile, relative: str) -> Path:
    """A path inside the AI's folder; anything that leaves it is refused."""
    folder = Path(profile.folder)
    path = folder / relative
    if not _inside(folder, path):
        raise AppError("MYAI_PATH_OUTSIDE", path=relative)
    return path


def versions(session: Session, ai_id: str) -> list[AIVersion]:
    query = select(AIVersion).where(AIVersion.ai_id == ai_id).order_by(col(AIVersion.version))
    return list(session.exec(query))


def latest(session: Session, ai_id: str) -> AIVersion | None:
    query = select(AIVersion).where(AIVersion.ai_id == ai_id).order_by(col(AIVersion.version).desc())
    return session.exec(query).first()


def snapshot(profile: AIProfile) -> dict[str, Any]:
    return {k: getattr(profile, k) for k in CONFIG_FIELDS}


def new_version(session: Session, profile: AIProfile, notes: str = "") -> AIVersion:
    """Each saved change is a new version; old versions are never edited."""
    top = session.exec(select(func.max(AIVersion.version)).where(AIVersion.ai_id == profile.id)).one()
    version = AIVersion(ai_id=profile.id, version=(top or 0) + 1, config_json=json.dumps(snapshot(profile)), notes=notes)
    session.add(version)
    return version


def write_manifest(session: Session, profile: AIProfile) -> None:
    """ai.json: a readable copy of the profile. The database stays the source of truth."""
    data = {
        "format": MANIFEST_FORMAT,
        "id": profile.id,
        "name": profile.name,
        "method": profile.method,
        "base": {"provider": profile.base_provider, "model": profile.base_model},
        "teacher": {"provider": profile.teacher_provider, "model": profile.teacher_model},
        "status": profile.status,
        "license_note": profile.license_note,
        "versions": [
            {"version": v.version, "kind": v.kind, "sha256": v.sha256, "created_at": v.created_at.isoformat()}
            for v in versions(session, profile.id)
        ],
        "updated_at": profile.updated_at.isoformat(),
    }
    path = file_in(profile, MANIFEST)
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        raise AppError("MYAI_FOLDER_INVALID", path=str(path.parent)) from e


def unusable_reason(session: Session, profile: AIProfile) -> str | None:
    """Why a chat cannot use this AI now, as an error code, or None."""
    if profile.status == "archived":
        return "AI_ARCHIVED"
    last = latest(session, profile.id)
    if profile.method == "scratch" and not (last and last.kind in TRAINED_KINDS):
        return "AI_NOT_TRAINED"  # a model made from zero has nothing to run until it is trained
    if not (profile.base_provider and profile.base_model):
        return "AI_NO_BASE_MODEL"
    return None


def agent_blocked(session: Session) -> str | None:
    return agent_policy.gate(agent_config.read(session), True, agent_admin.is_elevated())


def apply_to_chat(session: Session, chat: Chat, profile: AIProfile) -> None:
    """The chat takes the latest version's settings. Agent mode only while it is allowed: a
    profile can narrow what Settings allow, never widen it."""
    reason = unusable_reason(session, profile)
    if reason:
        raise AppError(reason, 409, name=profile.name)
    version = latest(session, profile.id)
    assert version is not None
    cfg = json.loads(version.config_json)
    chat.ai_id, chat.ai_version_id = profile.id, version.id
    chat.provider, chat.model = cfg["base_provider"], cfg["base_model"]
    chat.system_prompt = cfg["system_prompt"]
    chat.params_json = cfg["params_json"]
    chat.use_knowledge, chat.use_memory, chat.pivot_lang = cfg["use_knowledge"], cfg["use_memory"], cfg["pivot_lang"]
    chat.agent_mode = bool(cfg["agent_mode"]) and agent_blocked(session) is None


def folder_contents(profile: AIProfile) -> dict[str, Any]:
    folder = Path(profile.folder)
    files, size = 0, 0
    if folder.is_dir():
        for p in folder.rglob("*"):
            if p.is_file():
                files += 1
                size += p.stat().st_size
    return {"folder": str(folder), "exists": folder.is_dir(), "files": files, "bytes": size}


def delete_folder(profile: AIProfile) -> bool:
    """Delete the AI's folder only when its ai.json names this AI (never a folder it does not own)."""
    folder = Path(profile.folder)
    if not folder.is_dir():
        return False
    try:
        owner = json.loads((folder / MANIFEST).read_text(encoding="utf-8")).get("id")
    except (OSError, ValueError):
        owner = None
    if owner != profile.id or folder.resolve() == Path(folder.anchor).resolve():
        raise AppError("MYAI_FOLDER_NOT_OWNED", path=str(folder))
    shutil.rmtree(folder)
    return True


def touch(profile: AIProfile) -> None:
    profile.updated_at = now()
