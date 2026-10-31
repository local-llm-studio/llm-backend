"""My AI: the user's own models, each with its own folder and immutable versions.

Folder rules (security):
- One root: setting `myai.folder`, else LM Studio's models folder + /my-ai (LM Studio lists the
  .gguf files it finds there, so a trained model shows up without copying), else DATA_DIR/ais.
- Each AI gets <root>/<slug>; the slug is ASCII letters, digits and '-' plus part of its id, so
  Lao / Thai names never become Windows paths.
- Files are only written inside that folder, and a folder is deleted only if its ai.json names
  the same AI. Nothing from a folder is ever run.
- The folders are not added to the Agent's allowed folders.
"""

import hashlib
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
from ..models import AIProfile, AIVersion, Chat, EvalItem, now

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
    version = AIVersion(
        ai_id=profile.id, version=(top or 0) + 1, config_json=json.dumps(snapshot(profile)), notes=notes
    )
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
    """Why a chat cannot use this AI now, as an error code, or None.

    Only a trained version answers as this AI. The base model and the teacher help to train it;
    they never answer in its place."""
    if profile.status == "archived":
        return "AI_ARCHIVED"
    if latest_trained(session, profile.id) is None:
        return "AI_NOT_TRAINED"
    return None


def latest_trained(session: Session, ai_id: str) -> AIVersion | None:
    """The newest version that holds a trained model (training adds them, with where it was
    deployed: `deploy_provider` and `deploy_model` in its config)."""
    query = (
        select(AIVersion)
        .where(AIVersion.ai_id == ai_id, col(AIVersion.kind).in_(TRAINED_KINDS))
        .order_by(col(AIVersion.version).desc())
    )
    return session.exec(query).first()


def require_trained(session: Session, chat: Chat) -> None:
    """A chat set to an AI only gets replies from that AI's trained version."""
    if not chat.ai_id:
        return
    version = session.get(AIVersion, chat.ai_version_id) if chat.ai_version_id else None
    if version is None or version.kind not in TRAINED_KINDS:
        profile = session.get(AIProfile, chat.ai_id)
        raise AppError("AI_NOT_TRAINED", 409, name=profile.name if profile else "")


def version_gguf(session: Session, version: AIVersion) -> Path:
    """The GGUF file of a trained version, from its run's version.json (inside the AI's folder)."""
    profile = session.get(AIProfile, version.ai_id)
    run = str(json.loads(version.config_json or "{}").get("run") or "")
    try:
        if profile is None:
            raise AppError("AI_NOT_FOUND", 404)
        record = json.loads(file_in(profile, f"versions/{run}/version.json").read_text(encoding="utf-8"))
        path = file_in(profile, str(record.get("file") or ""))
    except (OSError, ValueError, AppError) as e:
        raise AppError("MYAI_FILE_MISSING", 409, file=version.artifact_path or run) from e
    if path.suffix.lower() != ".gguf" or not path.is_file():
        raise AppError("MYAI_FILE_MISSING", 409, file=version.artifact_path or path.name)
    return path


def builtin_engine_on(session: Session) -> bool:
    from ..routers import settings as settings_router

    return settings_router.read_all(session)["myai.engine"] == "builtin"


def builtin_provider(session: Session, engine: Any, chat: Chat) -> Any:
    """The built-in llama-server provider for a chat with a My AI when Settings › My AI chooses
    the built-in engine, else None (the chat uses LM Studio or Ollama as before)."""
    from ..providers.llamacpp import LlamaCppProvider
    from ..routers import settings as settings_router

    values = settings_router.read_all(session)
    if not chat.ai_id or not chat.ai_version_id or values["myai.engine"] != "builtin":
        return None
    version = session.get(AIVersion, chat.ai_version_id)
    if version is None or version.kind not in TRAINED_KINDS:
        return None
    gguf = version_gguf(session, version)
    return LlamaCppProvider(engine, gguf, gguf.stem, values["myai.engine_device"], values["myai.engine_context"])


BUILTIN = "llamacpp"  # the provider name of the built-in engine in Compare and Evaluate


def builtin_models(session: Session) -> list[dict[str, Any]]:
    """Every trained model file the built-in engine can run (smaller copies too): its name is the
    file name without .gguf, as the engine calls it."""
    out = []
    for v in session.exec(select(AIVersion).where(col(AIVersion.kind).in_(TRAINED_KINDS))):
        try:
            gguf = version_gguf(session, v)
        except AppError:
            continue
        profile = session.get(AIProfile, v.ai_id)
        out.append(
            {"name": gguf.stem, "ai_id": v.ai_id, "ai_name": profile.name if profile else "", "version": v.version,
             "bytes": gguf.stat().st_size}
        )  # fmt: skip
    return out


def builtin_by_name(session: Session, engine: Any, name: str) -> Any:
    """The built-in engine's provider for a trained model file, by its name (Compare, Evaluate)."""
    from ..providers.llamacpp import LlamaCppProvider
    from ..routers import settings as settings_router

    values = settings_router.read_all(session)
    for v in session.exec(select(AIVersion).where(col(AIVersion.kind).in_(TRAINED_KINDS))):
        try:
            gguf = version_gguf(session, v)
        except AppError:
            continue
        if gguf.stem == name:
            return LlamaCppProvider(
                engine, gguf, gguf.stem, values["myai.engine_device"], values["myai.engine_context"]
            )
    raise AppError("MODEL_NOT_FOUND", 404, provider=BUILTIN, model=name)


def agent_blocked(session: Session) -> str | None:
    return agent_policy.gate(agent_config.read(session), True, agent_admin.is_elevated())


def apply_to_chat(session: Session, chat: Chat, profile: AIProfile) -> None:
    """The chat answers with the AI's newest trained model (never the base model or the
    teacher), with the AI's current settings. The chat keeps that version and those settings
    even if the AI changes later. Agent mode only while it is allowed: a profile can narrow
    what Settings allow, never widen it."""
    reason = unusable_reason(session, profile)
    if reason:
        raise AppError(reason, 409, name=profile.name)
    version = latest_trained(session, profile.id)
    assert version is not None
    deployed = json.loads(version.config_json)
    if deployed.get("deploy_provider") and deployed.get("deploy_model"):
        chat.provider, chat.model = deployed["deploy_provider"], deployed["deploy_model"]
    elif builtin_engine_on(session):
        # not in LM Studio or Ollama: the built-in engine runs the file itself
        chat.provider, chat.model = None, version_gguf(session, version).stem
    else:
        raise AppError("AI_NOT_TRAINED", 409, name=profile.name)
    chat.ai_id, chat.ai_version_id = profile.id, version.id
    chat.system_prompt = profile.system_prompt
    chat.params_json = profile.params_json
    chat.use_knowledge, chat.use_memory, chat.pivot_lang = profile.use_knowledge, profile.use_memory, profile.pivot_lang
    chat.agent_mode = profile.agent_mode and agent_blocked(session) is None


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
    try:
        shutil.rmtree(folder)
    except PermissionError as e:  # a GGUF still loaded in LM Studio / Ollama
        raise AppError("MYAI_FILE_IN_USE", 409, path=str(e.filename or folder)) from e
    return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


# Training data the app collects for an AI (Compare, Review answers, by hand). JSONL lines of
# {"messages": [...], "meta": {...}}; training/prepare.py reads "messages" and ignores "meta".
SOURCE_DIR = "datasets/source"
SOURCE_FILE = re.compile(r"^[A-Za-z0-9_.-]{1,80}\.jsonl$")
ROLES = {"system", "user", "assistant"}
NL = chr(10)  # JSONL line ends: LF on every OS


def check_messages(messages: list[dict[str, Any]]) -> None:
    ok = bool(messages) and all(
        isinstance(m, dict) and m.get("role") in ROLES and isinstance(m.get("content"), str) and m["content"].strip()
        for m in messages
    )
    if not ok or messages[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in messages):
        raise AppError("DATASET_INVALID")


def append_records(profile: AIProfile, file: str, records: list[dict[str, Any]]) -> int:
    path = file_in(profile, f"{SOURCE_DIR}/{file}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline=NL) as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + NL)
    return len(records)


def write_source(profile: AIProfile, file: str, text: str) -> None:
    path = file_in(profile, f"{SOURCE_DIR}/{file}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline=NL)


def dataset_summary(profile: AIProfile) -> dict[str, Any]:
    """The source files (records per file) and, if prepared, the last split's card."""
    folder = Path(profile.folder) / SOURCE_DIR
    files = []
    for p in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        with p.open(encoding="utf-8-sig") as f:
            files.append({"name": p.name, "records": sum(1 for line in f if line.strip()), "bytes": p.stat().st_size})
    card_path = Path(profile.folder) / "datasets" / "card.json"
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        card = None
    try:
        held = json.loads((Path(profile.folder) / "datasets" / "locked_split.json").read_text(encoding="utf-8"))
        locked = {name: len(held.get(name) or []) for name in ("val", "test")}
    except (OSError, ValueError, AttributeError):
        locked = None  # not locked: each run splits the data again
    try:
        weights = json.loads((Path(profile.folder) / "datasets" / "weights.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        weights = {}
    for f in files:
        f["weight"] = weights.get(f["name"], 1) if isinstance(weights, dict) else 1
    return {"files": files, "records": sum(f["records"] for f in files), "card": card, "locked": locked}


def remove_source(profile: AIProfile, file: str) -> None:
    if not SOURCE_FILE.fullmatch(file):
        raise AppError("DATASET_INVALID")
    file_in(profile, f"{SOURCE_DIR}/{file}").unlink(missing_ok=True)


def write_eval_exclude(session: Session, profile: AIProfile) -> Path | None:
    """The AI's evaluation set as eval/eval-set.jsonl, given to prepare as --exclude so its
    questions are never trained on. The general set of the forgetting check too."""
    from .forgetting import general_prompts

    items = (
        list(session.exec(select(EvalItem).where(EvalItem.set_id == profile.eval_set_id)))
        if profile.eval_set_id
        else []
    )
    general = general_prompts(session)
    if not items and not general:
        return None
    path = file_in(profile, "eval/eval-set.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"prompt": i.prompt, "reference": i.reference}, ensure_ascii=False) + NL for i in items]
    lines += [json.dumps({"prompt": p}, ensure_ascii=False) + NL for p in general]
    path.write_text("".join(lines), encoding="utf-8", newline=NL)
    return path


def touch(profile: AIProfile) -> None:
    profile.updated_at = now()
