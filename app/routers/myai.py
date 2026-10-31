"""My AI: list, create, edit (a new version each time), duplicate, archive, delete,
import and export of the user's own models, their training data and evaluation set, and the
registration of trained versions. Chats answer only with an AI's trained model."""

import asyncio
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlmodel import Session, col, select
from starlette.background import BackgroundTask

from ..db import get_engine
from ..errors import AppError
from ..models import AIProfile, AIVersion, Chat, EvalSet, new_id, now
from ..providers import get_provider
from ..services import ai_package, corrections, dataset_import, dataset_view
from ..services import myai as service
from ..services.training import HF_REPO
from . import settings as settings_router
from .chats import _clean_params
from .deps import SessionDep

router = APIRouter()

MAX_IMPORT = 100
EXPORT_FORMAT = "local-llm-studio.ai-export/1"
Method = Literal["scratch", "finetune", "distill"]


class ProfileBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    # one emoji (or a short symbol); a few code points so flags and skin tones fit
    icon: str = Field(default="", max_length=16)
    method: Method
    # "huggingface": the model it is trained from (a repository); ollama / lmstudio: older profiles
    base_provider: Literal["huggingface", "ollama", "lmstudio"] | None = None
    base_model: str | None = Field(default=None, max_length=300)
    teacher_provider: Literal["ollama", "lmstudio", "myai"] | None = None
    teacher_model: str | None = Field(default=None, max_length=300)
    system_prompt: str = Field(default="", max_length=20_000)
    params: dict[str, Any] = Field(default_factory=dict)
    use_knowledge: bool = False
    use_memory: bool = True
    # Its chats get the most similar reviewed examples of its data (few-shot)
    example_bank: bool = True
    agent_mode: bool = False
    pivot_lang: Literal["", "en", "th"] = ""
    license_note: str = Field(default="", max_length=2000)
    eval_set_id: str | None = None


class StatusBody(BaseModel):
    status: Literal["draft", "ready", "archived"]


class ImportBody(BaseModel):
    format: str
    ais: list[dict[str, Any]] = Field(max_length=MAX_IMPORT)


def _root(request: Request, session: Session) -> Path:
    return service.root(settings_router.read_all(session), request.app.state.cfg.data_dir)


def _get(session: Session, ai_id: str) -> AIProfile:
    profile = session.get(AIProfile, ai_id)
    if profile is None:
        raise AppError("AI_NOT_FOUND", 404, ai_id=ai_id)
    return profile


def _check(session: Session, body: ProfileBody, self_id: str | None = None) -> dict[str, Any]:
    """Rules per method, and no permission beyond what Settings allow."""
    base = bool(body.base_provider and (body.base_model or "").strip())
    teacher = bool(body.teacher_provider and (body.teacher_model or "").strip())
    if body.method in ("finetune", "distill") and not base:
        raise AppError("PROFILE_INVALID", field="base_model")
    if body.base_provider == "huggingface" and base and not HF_REPO.fullmatch((body.base_model or "").strip()):
        raise AppError("PROFILE_INVALID", field="base_model")
    if body.method == "distill" and not teacher:
        raise AppError("PROFILE_INVALID", field="teacher_model")
    if body.teacher_provider == "myai" and teacher:
        if body.teacher_model == self_id or session.get(AIProfile, body.teacher_model) is None:
            raise AppError("PROFILE_INVALID", field="teacher_model")
    if body.eval_set_id and session.get(EvalSet, body.eval_set_id) is None:
        raise AppError("EVAL_SET_NOT_FOUND", 404, set_id=body.eval_set_id)
    if body.agent_mode and service.agent_blocked(session):
        raise AppError("PROFILE_PERMISSION_EXCEEDED", 403, field="agent_mode")
    fields = body.model_dump(exclude={"params"})
    fields["params_json"] = json.dumps(_clean_params(body.params))
    if body.method == "scratch" and not base:
        fields["base_provider"] = fields["base_model"] = None
    if body.method != "distill":
        fields["teacher_provider"] = fields["teacher_model"] = None
    for key in ("base_model", "teacher_model"):
        fields[key] = (fields[key] or "").strip() or None
    fields["name"] = body.name.strip()
    fields["icon"] = "".join(body.icon.split())
    return fields


def _quick_test(session: Session, p: AIProfile) -> dict[str, Any] | None:
    from ..services.training import quick_summary

    trained = service.latest_trained(session, p.id)
    run = str(json.loads(trained.config_json or "{}").get("run") or "") if trained else ""
    return quick_summary(Path(p.folder) / "training" / run) if RUN.fullmatch(run) else None


def to_dict(session: Session, p: AIProfile, with_versions: bool = False) -> dict[str, Any]:
    last = service.latest(session, p.id)
    out: dict[str, Any] = {
        "id": p.id,
        "name": p.name,
        "icon": p.icon,
        "slug": p.slug,
        "method": p.method,
        "base_provider": p.base_provider,
        "base_model": p.base_model,
        "teacher_provider": p.teacher_provider,
        "teacher_model": p.teacher_model,
        "system_prompt": p.system_prompt,
        "params": json.loads(p.params_json or "{}"),
        "use_knowledge": p.use_knowledge,
        "use_memory": p.use_memory,
        "example_bank": p.example_bank,
        "agent_mode": p.agent_mode,
        "pivot_lang": p.pivot_lang,
        "license_note": p.license_note,
        "eval_set_id": p.eval_set_id,
        "status": p.status,
        "folder": p.folder,
        "version": last.version if last else 0,
        "trained": service.latest_trained(session, p.id) is not None,
        "unusable_reason": service.unusable_reason(session, p),
        # the quick test of the trained version chats use (its run), to warn before choosing it
        "quick_test": _quick_test(session, p),
        "created_at": p.created_at.isoformat(),
        "updated_at": p.updated_at.isoformat(),
    }
    if with_versions:
        out["versions"] = [
            {
                "id": v.id,
                "version": v.version,
                "kind": v.kind,
                "notes": v.notes,
                "sha256": v.sha256,
                "created_at": v.created_at.isoformat(),
                # where a trained version runs (to evaluate or chat with it)
                **_deployed_on(v),
            }
            for v in service.versions(session, p.id)
        ]
    return out


def _deployed_on(v: AIVersion) -> dict[str, Any]:
    if v.kind not in service.TRAINED_KINDS:
        return {"deploy_provider": None, "deploy_model": None}
    cfg = json.loads(v.config_json or "{}")
    return {"deploy_provider": cfg.get("deploy_provider"), "deploy_model": cfg.get("deploy_model")}


def _create(request: Request, session: Session, fields: dict[str, Any], notes: str = "") -> AIProfile:
    ai_id = new_id()
    slug = service.make_slug(fields["name"], ai_id)
    folder = service.create_folder(_root(request, session), slug)
    profile = AIProfile(id=ai_id, slug=slug, folder=str(folder), **fields)
    session.add(profile)
    session.flush()
    service.new_version(session, profile, notes)
    session.commit()
    service.write_manifest(session, profile)
    session.refresh(profile)
    return profile


@router.get("/api/myai")
def list_ais(request: Request, session: SessionDep) -> dict:
    items = session.exec(select(AIProfile).order_by(col(AIProfile.updated_at).desc()))
    return {"root": str(_root(request, session)), "items": [to_dict(session, p, with_versions=True) for p in items]}


@router.post("/api/myai")
def create_ai(body: ProfileBody, request: Request, session: SessionDep) -> dict:
    return to_dict(session, _create(request, session, _check(session, body)), with_versions=True)


@router.get("/api/myai/export")
def export_ais(session: SessionDep) -> dict:
    """Profiles only: no folders, paths, datasets or model files."""
    keep = (
        "name",
        "icon",
        "method",
        "base_provider",
        "base_model",
        "teacher_provider",
        "teacher_model",
        "system_prompt",
        "use_knowledge",
        "use_memory",
        "agent_mode",
        "pivot_lang",
        "license_note",
    )
    ais = []
    for p in session.exec(select(AIProfile).order_by(col(AIProfile.created_at))):
        item = {k: getattr(p, k) for k in keep}
        item["params"] = json.loads(p.params_json or "{}")
        if item["teacher_provider"] == "myai":
            item["teacher_provider"] = item["teacher_model"] = None  # an id means nothing elsewhere
        ais.append(item)
    return {"format": EXPORT_FORMAT, "ais": ais}


@router.post("/api/myai/import")
def import_ais(body: ImportBody, request: Request, session: SessionDep) -> dict:
    """An imported file is untrusted: each AI starts as a draft with Agent mode off, and gets a
    new id and folder (paths in the file are ignored)."""
    if body.format != EXPORT_FORMAT:
        raise AppError("PROFILE_INVALID", field="format")
    imported, skipped = 0, 0
    for raw in body.ais:
        try:
            item = ProfileBody.model_validate({**raw, "agent_mode": False})
            if item.teacher_provider == "myai":
                item.teacher_provider = item.teacher_model = None
            fields = _check(session, item)
        except (ValueError, AppError):
            skipped += 1
            continue
        _create(request, session, fields, notes="imported")
        imported += 1
    return {"imported": imported, "skipped": skipped}


@router.get("/api/myai/{ai_id}")
def get_ai(ai_id: str, session: SessionDep) -> dict:
    return to_dict(session, _get(session, ai_id), with_versions=True)


@router.put("/api/myai/{ai_id}")
def update_ai(ai_id: str, body: ProfileBody, session: SessionDep) -> dict:
    """Saving creates a new version. Chats keep the version they started with. The method is
    fixed once created (it decides what the folder will hold)."""
    profile = _get(session, ai_id)
    if body.method != profile.method:
        raise AppError("PROFILE_INVALID", field="method")
    for key, value in _check(session, body, self_id=ai_id).items():
        setattr(profile, key, value)
    service.touch(profile)
    session.add(profile)
    service.new_version(session, profile)
    session.commit()
    service.write_manifest(session, profile)
    return to_dict(session, profile, with_versions=True)


@router.post("/api/myai/{ai_id}/duplicate")
def duplicate_ai(ai_id: str, request: Request, session: SessionDep) -> dict:
    src = _get(session, ai_id)
    fields = {k: getattr(src, k) for k in service.CONFIG_FIELDS}
    fields.update(
        name=f"{src.name} (2)"[:80], icon=src.icon, license_note=src.license_note, eval_set_id=src.eval_set_id
    )
    if fields["agent_mode"] and service.agent_blocked(session):
        fields["agent_mode"] = False
    return to_dict(session, _create(request, session, fields, notes=f"copy of {src.name}"), with_versions=True)


@router.post("/api/myai/{ai_id}/status")
def set_status(ai_id: str, body: StatusBody, session: SessionDep) -> dict:
    profile = _get(session, ai_id)
    profile.status = body.status
    service.touch(profile)
    session.add(profile)
    session.commit()
    service.write_manifest(session, profile)
    return to_dict(session, profile)


@router.get("/api/myai/{ai_id}/delete-preview")
def delete_preview(ai_id: str, session: SessionDep) -> dict:
    profile = _get(session, ai_id)
    chats = session.exec(select(Chat.id).where(Chat.ai_id == ai_id)).all()
    return {**service.folder_contents(profile), "chats": len(chats)}


@router.delete("/api/myai/{ai_id}")
async def delete_ai(ai_id: str, session: SessionDep, delete_files: bool = False) -> dict:
    """Chats that used it keep their messages and settings (they just stop being locked).
    Its folder is removed only when asked, and only if it is that AI's own folder; its models are
    unloaded from LM Studio first (a loaded file cannot be deleted)."""
    profile = _get(session, ai_id)
    trained = {
        json.loads(v.config_json or "{}").get("deploy_model")
        for v in service.versions(session, ai_id)
        if v.kind in service.TRAINED_KINDS
    } - {None}
    if delete_files:
        try:
            lmstudio = get_provider("lmstudio", session)
            slug = Path(profile.folder).name
            for key in await lmstudio.list_loaded():
                if slug in key:
                    await lmstudio.unload(key)
        except AppError:
            pass  # not running: nothing holds the files
    removed = await asyncio.to_thread(service.delete_folder, profile) if delete_files else False
    for chat in session.exec(select(Chat).where(Chat.ai_id == ai_id)):
        chat.ai_id = chat.ai_version_id = None
        if removed and chat.model in trained:
            chat.model = None  # its trained model was deleted with the folder: the user picks one
        session.add(chat)
    for other in session.exec(
        select(AIProfile).where(AIProfile.teacher_provider == "myai", AIProfile.teacher_model == ai_id)
    ):
        other.teacher_model = None  # a teacher that is gone; the profile shows it as missing
        session.add(other)
    session.delete(profile)
    session.commit()
    return {"deleted": ai_id, "files_deleted": removed}


RUN = re.compile(r"[A-Za-z0-9_-]{1,64}")
VERSION_FORMAT = "local-llm-studio.ai-version/1"


def _exports(session: Session, profile: AIProfile) -> list[dict[str, Any]]:
    """Runs that training/export.py wrote to versions/<run>/version.json in the AI's folder."""
    base = Path(profile.folder) / "versions"
    by_sha = {}
    for v in service.versions(session, profile.id):
        if v.sha256:
            by_sha[v.sha256] = json.loads(v.config_json or "{}").get("run")
    found = []
    for record in sorted(base.glob("*/version.json")) if base.is_dir() else []:
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("format") != VERSION_FORMAT or not RUN.fullmatch(str(data.get("run", ""))):
            continue
        owner = by_sha.get(data.get("sha256"))
        found.append(
            {
                "run": data["run"],
                "file": data.get("file"),
                "bytes": data.get("bytes"),
                "base_model": data.get("base_model"),
                "measured": data.get("measured"),
                "ollama_model": (data.get("deploy") or {}).get("ollama"),
                "quantization": data.get("quantization"),
                # a smaller copy made from this run's file (Make a smaller copy)
                "from_run": data.get("from_run"),
                "registered": owner == data["run"],
                # the very same model file as a registered run (same base, data, settings, seed)
                "duplicate_of": owner if owner and owner != data["run"] else None,
            }
        )
    return found


@router.get("/api/myai/{ai_id}/exports")
def list_exports(ai_id: str, session: SessionDep) -> list[dict]:
    return _exports(session, _get(session, ai_id))


class RegisterBody(BaseModel):
    run: str = Field(pattern=rf"^{RUN.pattern}$")  # anchored: pydantic patterns search anywhere
    # where the exported model is looked for; "auto" tries LM Studio, then Ollama
    provider: Literal["auto", "lmstudio", "ollama"] = "auto"


def match_lmstudio(models: list[dict], record: dict[str, Any], slug: str) -> str | None:
    """LM Studio does not report file paths. The GGUF sits in models/my-ai/<slug>/, so its entry
    has publisher "my-ai"; among those, the one with the recorded file size, else the one whose
    key names this AI's slug or file."""
    stem = Path(str(record.get("file") or "")).stem.lower()
    ours = [
        m for m in models if str(m.get("publisher", "")).lower() == "my-ai" or slug in str(m.get("key", "")).lower()
    ]
    by_size = [m for m in ours if record.get("bytes") and m.get("size_bytes") == record["bytes"]]
    by_name = [m for m in ours if stem and stem in str(m.get("key", "")).lower()] or [
        m for m in ours if slug in str(m.get("key", "")).lower()
    ]
    found = by_size if len(by_size) == 1 else by_name if len(by_name) == 1 else []
    return str(found[0]["key"]) if found else None


async def _deployed(session: Session, record: dict[str, Any], slug: str, provider: str) -> tuple[str, str] | None:
    """(provider, model name) where the exported model can be used now, or None."""
    if provider in ("auto", "lmstudio"):
        try:
            native = await get_provider("lmstudio", session).native_models()  # type: ignore[attr-defined]
        except AppError:
            native = None  # LM Studio is not running
        key = match_lmstudio(native or [], record, slug)
        if key:
            return "lmstudio", key
    if provider in ("auto", "ollama"):
        name = (record.get("deploy") or {}).get("ollama")
        try:
            installed = {m.name for m in await get_provider("ollama", session).list_models()}
        except AppError:
            installed = set()
        if isinstance(name, str) and name and (name in installed or f"{name}:latest" in installed):
            return "ollama", name
    return None


async def refresh_deploys(session: Session, profile: AIProfile) -> None:
    """LM Studio names a model by its folder while it holds one file, by the file path once there
    are several: after files come or go, point each trained version (and its chats) at the name
    LM Studio uses now. Versions it cannot find are left as they are."""
    for v in service.versions(session, profile.id):
        if v.kind not in service.TRAINED_KINDS:
            continue
        cfg = json.loads(v.config_json or "{}")
        run = str(cfg.get("run") or "")
        if not RUN.fullmatch(run):
            continue
        try:
            record = json.loads(service.file_in(profile, f"versions/{run}/version.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, AppError):
            continue
        deployed = await _deployed(session, record, Path(profile.folder).name, "auto")
        if deployed and (cfg.get("deploy_provider"), cfg.get("deploy_model")) != deployed:
            cfg["deploy_provider"], cfg["deploy_model"] = deployed
            v.config_json = json.dumps(cfg)
            session.add(v)
            for chat in session.exec(select(Chat).where(Chat.ai_version_id == v.id)):
                chat.provider, chat.model = deployed
                session.add(chat)
    session.commit()


class QuantizeBody(BaseModel):
    quant: str = Field(pattern="^(q4_k_m|q5_k_m|q8_0)$")


@router.post("/api/myai/{ai_id}/runs/{run}/quantize")
# async: the background task needs the event loop
async def quantize_run(ai_id: str, run: str, body: QuantizeBody, request: Request, session: SessionDep) -> dict:
    """A smaller copy of a run's GGUF (app/services/quantize.py), registered when it can be."""
    if not RUN.fullmatch(run):
        raise AppError("MYAI_VERSION_INVALID", 404, run=run)
    profile = _get(session, ai_id)

    async def register(new_run: str) -> None:
        with Session(get_engine()) as s:
            fresh = s.get(AIProfile, ai_id)
            if fresh is None:
                raise AppError("AI_NOT_FOUND", 404)
            await register_run(s, fresh, new_run)

    return request.app.state.quantize.start(profile, run, body.quant, register)


@router.get("/api/myai/{ai_id}/runs/{run}/new-data")
def run_new_data(ai_id: str, run: str, session: SessionDep) -> dict:
    """For "continue training": the questions in the AI's data now that the run has not seen."""
    if not RUN.fullmatch(run):
        raise AppError("MYAI_VERSION_INVALID", 404, run=run)
    return dataset_import.new_since(_get(session, ai_id), run)


@router.get("/api/quantize/status")
def quantize_status(request: Request) -> dict:
    return request.app.state.quantize.status()


@router.post("/api/myai/{ai_id}/register")
async def register_export(ai_id: str, body: RegisterBody, session: SessionDep) -> dict:
    return await register_run(session, _get(session, ai_id), body.run, body.provider)


async def register_run(session: Session, profile: AIProfile, run: str, provider: str = "auto") -> dict:
    """Make an exported training run a trained version: the record must belong to this AI, the
    GGUF must be inside its folder with the recorded SHA-256, and LM Studio or Ollama must list
    the model. Then chats can use the AI (they answer with this model, never the base model).
    Also used by the in-app training job after its export step."""
    body = RegisterBody(run=run, provider=provider)  # type: ignore[arg-type]
    record_path = service.file_in(profile, f"versions/{body.run}/version.json")
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AppError("MYAI_VERSION_INVALID", 404, run=body.run) from e
    if record.get("format") != VERSION_FORMAT or record.get("ai_id") != profile.id or record.get("run") != body.run:
        raise AppError("MYAI_VERSION_INVALID", run=body.run)
    gguf = service.file_in(profile, str(record.get("file") or ""))
    if gguf.suffix.lower() != ".gguf" or not gguf.is_file():
        raise AppError("MYAI_VERSION_INVALID", run=body.run)
    sha = await asyncio.to_thread(service.sha256_file, gguf)
    if sha != record.get("sha256"):
        raise AppError("MYAI_HASH_MISMATCH", run=body.run)
    deployed = await _deployed(session, record, Path(profile.folder).name, body.provider)
    for v in service.versions(session, profile.id):
        if v.sha256 != sha:
            continue
        cfg = json.loads(v.config_json or "{}")
        if cfg.get("run") != body.run:
            # the same model file as another run (same base, data, settings and seed)
            raise AppError("MYAI_DUPLICATE_RUN", 409, run=body.run, same_as=str(cfg.get("run") or ""))
        if deployed and (cfg.get("deploy_provider"), cfg.get("deploy_model")) != deployed:
            # already registered: LM Studio may now name it differently (e.g. a second file in the
            # folder turns its key into the file path); follow it, and move its chats along
            cfg["deploy_provider"], cfg["deploy_model"] = deployed
            v.config_json = json.dumps(cfg)
            session.add(v)
            for chat in session.exec(select(Chat).where(Chat.ai_version_id == v.id)):
                chat.provider, chat.model = deployed
                session.add(chat)
            session.commit()
        return to_dict(session, profile, with_versions=True)
    if deployed is None and not service.builtin_engine_on(session):
        raise AppError("AI_DEPLOY_MISSING", 409, model=f"my-ai/{Path(profile.folder).name}/{gguf.name}")
    # with the built-in engine the file itself is enough; LM Studio or Ollama may list it later
    deploy_provider, model = deployed or (None, None)
    top = max((v.version for v in service.versions(session, profile.id)), default=0)
    config = {
        "deploy_provider": deploy_provider,
        "deploy_model": model,
        "run": body.run,
        "base_model": record.get("base_model"),
        "quantization": record.get("quantization"),
        "measured": record.get("measured"),
        "metrics": record.get("metrics"),
        "dataset_counts": (record.get("dataset_card") or {}).get("counts"),
    }
    session.add(
        AIVersion(
            ai_id=profile.id,
            version=top + 1,
            kind="merged",
            config_json=json.dumps(config),
            artifact_path=gguf.name,
            sha256=sha,
            notes=f"trained: {body.run}",
        )
    )
    service.touch(profile)
    session.add(profile)
    session.commit()
    service.write_manifest(session, profile)
    return to_dict(session, profile, with_versions=True)


# --- One AI as one .zip, to move it to another PC ------------------------------------------


def _profile_for_package(profile: AIProfile) -> dict[str, Any]:
    item = {k: getattr(profile, k) for k in ai_package.PROFILE_FIELDS}
    item["params"] = json.loads(profile.params_json or "{}")
    item["status"] = profile.status
    if item["teacher_provider"] == "myai":
        item["teacher_provider"] = item["teacher_model"] = None  # an id means nothing elsewhere
    return item


def _tmp_dir(request: Request) -> Path:
    folder = request.app.state.cfg.data_dir / "tmp"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@router.get("/api/myai/{ai_id}/package")
async def export_package(ai_id: str, request: Request, session: SessionDep, training: bool = False) -> FileResponse:
    """The AI as one .zip: settings, training data, trained versions (and training runs if asked)."""
    profile = _get(session, ai_id)
    folder = Path(profile.folder)
    if not folder.is_dir():
        raise AppError("MYAI_FOLDER_MISSING", 404, folder=str(folder))
    out = _tmp_dir(request) / f"{profile.slug}-{new_id()[:8]}.zip"
    try:
        await asyncio.to_thread(ai_package.write_package, out, _profile_for_package(profile), folder, training)
    except OSError as e:
        out.unlink(missing_ok=True)
        raise AppError("AI_PACKAGE_FAILED", 500, reason=str(e)[:200]) from e
    name = re.sub(r"[^\w.-]+", "-", profile.name).strip("-") or profile.slug
    return FileResponse(
        out,
        media_type="application/zip",
        filename=f"{name}-my-ai.zip",
        background=BackgroundTask(out.unlink, missing_ok=True),  # the copy goes once it is sent
    )


@router.post("/api/myai/package")
async def import_package(request: Request, session: SessionDep) -> dict:
    """A .zip from "Download as .zip" (the raw body) becomes a new AI, ready to use when its
    versions can be registered (LM Studio or Ollama must list the model)."""
    tmp = _tmp_dir(request) / f"import-{new_id()}.zip"
    try:
        with tmp.open("wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        return await _import_package(request, session, tmp)
    finally:
        tmp.unlink(missing_ok=True)


async def _import_package(request: Request, session: Session, tmp: Path) -> dict:
    try:
        z = zipfile.ZipFile(tmp)
    except (zipfile.BadZipFile, OSError) as e:
        raise AppError("AI_PACKAGE_INVALID", 400, reason="not_zip") from e
    with z:
        manifest = ai_package.read_manifest(z)
        raw = manifest["profile"]
        try:
            # untrusted: Agent mode off; an AI used as teacher on the other PC means nothing here
            item = ProfileBody.model_validate({**raw, "agent_mode": False, "status": None})
        except ValueError as e:
            raise AppError("AI_PACKAGE_INVALID", 400, reason="profile") from e
        if item.teacher_provider == "myai":
            item.teacher_provider = item.teacher_model = None
        fields = _check(session, item)
        root = _root(request, session)
        root.mkdir(parents=True, exist_ok=True)
        entries = ai_package.check_entries(z, ai_package.free_space(root))
        profile = _create(request, session, fields, notes="imported package")
        folder = Path(profile.folder)
        try:
            await asyncio.to_thread(ai_package.unpack, z, entries, folder)
        except AppError:
            shutil.rmtree(folder, ignore_errors=True)
            session.delete(profile)
            session.commit()
            raise
    runs = await asyncio.to_thread(ai_package.relink_versions, folder, profile.id)
    registered, pending = [], []
    for run in runs:
        try:
            await register_run(session, profile, run)
            registered.append(run)
        except AppError as e:
            pending.append({"run": run, "code": e.code})
    session.refresh(profile)
    if registered and raw.get("status") == "ready":
        profile.status = "ready"
        service.touch(profile)
        session.add(profile)
        session.commit()
        service.write_manifest(session, profile)
    return {"ai": to_dict(session, profile, with_versions=True), "registered": registered, "pending": pending}


# --- Training data of an AI (Compare, Review answers) ------------------------------------------


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=50_000)


class RecordBody(BaseModel):
    messages: list[Message] = Field(min_length=2, max_length=50)
    # where the answer came from; a model's answer is marked so its license can be checked
    source_kind: Literal["human", "compare", "teacher"] = "human"
    source_model: str | None = Field(default=None, max_length=300)
    # typed in by hand on the Data page: kept in a file of its own
    file: Literal["collected.jsonl", "manual.jsonl"] = "collected.jsonl"


class CheckBody(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=50)
    max_seq_length: int | None = Field(default=None, ge=64, le=32768)  # None: the AI's last run


class FromReviewBody(BaseModel):
    sources: list[Literal["corrections", "thumbs_up"]] = Field(min_length=1, max_length=2)


@router.get("/api/myai/{ai_id}/dataset")
def get_dataset(ai_id: str, session: SessionDep) -> dict:
    return service.dataset_summary(_get(session, ai_id))


@router.get("/api/myai/{ai_id}/dataset/view")
def view_files(ai_id: str, session: SessionDep) -> dict:
    """The files the data viewer can open: the last split (train / val / test), then sources."""
    return {"files": dataset_view.files(_get(session, ai_id))}


@router.get("/api/myai/{ai_id}/dataset/view/{file}")
def view_rows(
    ai_id: str,
    file: str,
    session: SessionDep,
    q: str = Query("", max_length=dataset_view.MAX_QUERY),
    offset: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=dataset_view.MAX_LIMIT),
    problems: bool = False,
    lang: Literal["", "lo", "th", "en", "other"] = "",
) -> dict:
    """One page of a dataset file: search, problems flagged as prepare would, and the language of
    the answers (to find the rows to translate)."""
    return dataset_view.rows(_get(session, ai_id), file, q, offset, limit, problems, lang)


class RowBody(BaseModel):
    original: list[Message] = Field(min_length=1, max_length=50)  # the row as the viewer showed it
    messages: list[Message] | None = Field(default=None, min_length=2, max_length=50)


@router.put("/api/myai/{ai_id}/dataset/view/{file}/{line}")
def edit_row(ai_id: str, file: str, line: int, body: RowBody, session: SessionDep) -> dict:
    """One conversation of a source file, corrected in the data viewer."""
    if body.messages is None:
        raise AppError("DATASET_INVALID")
    profile = _get(session, ai_id)
    dataset_view.change_row(
        profile, file, line, [m.model_dump() for m in body.original], [m.model_dump() for m in body.messages]
    )
    return service.dataset_summary(profile)


@router.post("/api/myai/{ai_id}/dataset/view/{file}/{line}/delete")
def delete_row(ai_id: str, file: str, line: int, body: RowBody, session: SessionDep) -> dict:
    """One conversation of a source file, removed in the data viewer."""
    profile = _get(session, ai_id)
    dataset_view.change_row(profile, file, line, [m.model_dump() for m in body.original], None)
    return service.dataset_summary(profile)


@router.post("/api/myai/{ai_id}/dataset/records")
def add_record(ai_id: str, body: RecordBody, session: SessionDep) -> dict:
    """One conversation (question + chosen or corrected answer) into datasets/source/collected.jsonl."""
    profile = _get(session, ai_id)
    messages = [m.model_dump() for m in body.messages]
    service.check_messages(messages)
    meta = {"source_kind": body.source_kind, "source_model": body.source_model, "added_at": now().isoformat()}
    service.append_records(profile, body.file, [{"messages": messages, "meta": meta}])
    return service.dataset_summary(profile)


@router.post("/api/myai/{ai_id}/dataset/check")
def check_record(ai_id: str, body: CheckBody, session: SessionDep) -> dict:
    """The checks of an import for one conversation typed in by hand, before it is saved."""
    report = dataset_import.check(_get(session, ai_id), [[m.model_dump() for m in body.messages]], body.max_seq_length)
    report.pop("keep")
    return report


@router.post("/api/myai/{ai_id}/dataset/import")
async def import_dataset(
    ai_id: str,
    request: Request,
    session: SessionDep,
    filename: str = Query(min_length=1, max_length=200),
    question: int = Query(-1, ge=-1, le=1000),
    answer: int = Query(-1, ge=-1, le=1000),
    system: int = Query(-1, ge=-1, le=1000),
    header: bool = True,
    max_seq_length: int | None = Query(None, ge=64, le=32768),
    save: bool = False,
) -> dict:
    """An Excel, CSV or JSONL file (the raw body). Without the question and answer columns: its
    columns, first rows and a guess of the columns. With them (or for JSONL of conversations): the
    checks, and with save the rows that pass go to datasets/source/import-<name>.jsonl (empty rows
    and questions already in the data are left out)."""
    profile = _get(session, ai_id)
    dataset_import.file_kind(filename)
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > dataset_import.MAX_BYTES:
            raise AppError("FILE_TOO_LARGE", limit=dataset_import.MAX_BYTES)
    rows, conversations = await asyncio.to_thread(dataset_import.read_table, filename, bytes(data))
    out: dict[str, Any] = {"kind": "messages" if conversations is not None else "table"}
    if conversations is None:
        columns = rows[0] if header and rows else [f"{i + 1}" for i in range(max((len(r) for r in rows), default=0))]
        body = rows[1:] if header else rows
        out |= {
            "columns": columns,
            "sample": body[: dataset_import.SAMPLE_ROWS],
            "guess": dataset_import.guess_columns(columns) if header else {},
        }
        if question < 0 or answer < 0:
            out["total"] = min(len(body), dataset_import.MAX_ROWS)
            return out
        if question == answer:
            raise AppError("INVALID_PARAM", key="answer")
        conversations = dataset_import.to_conversations(
            body[: dataset_import.MAX_ROWS], question, answer, system if system >= 0 else None
        )
    else:
        out["sample"] = conversations[: dataset_import.SAMPLE_ROWS]
        conversations = conversations[: dataset_import.MAX_ROWS]
    report = dataset_import.check(profile, conversations, max_seq_length)
    keep = report.pop("keep")
    out |= {"total": len(conversations), "report": report}
    if save and keep:
        name = dataset_import.safe_name(filename)
        meta = {"source_kind": "human", "source_file": filename[:200], "added_at": now().isoformat()}
        service.append_records(profile, name, [{"messages": conversations[i], "meta": meta} for i in keep])
        out |= {"saved": len(keep), "file": name, "summary": service.dataset_summary(profile)}
    return out


@router.post("/api/myai/{ai_id}/dataset/from-review")
def add_from_review(ai_id: str, body: FromReviewBody, session: SessionDep) -> dict:
    """Corrected answers and answers rated good (Review answers), redacted best effort, as
    datasets/source/review.jsonl (replaced each time, so nothing is counted twice)."""
    from ..services import data_backups

    profile = _get(session, ai_id)
    if service.file_in(profile, f"{service.SOURCE_DIR}/review.jsonl").is_file():
        data_backups.take(Path(profile.folder), "from_review")  # it replaces review.jsonl
    text, _ = corrections.dataset(session, list(body.sources), redact_text=True)
    service.write_source(profile, "review.jsonl", text)
    return service.dataset_summary(profile)


class WeightBody(BaseModel):
    file: str = Field(min_length=1, max_length=100)
    times: int = Field(ge=1, le=3)


@router.put("/api/myai/{ai_id}/dataset/weights")
def set_weight(ai_id: str, body: WeightBody, session: SessionDep) -> dict:
    """How many times a source file's rows are trained on (e.g. data typed by hand, 2 or 3)."""
    profile = _get(session, ai_id)
    if not service.SOURCE_FILE.fullmatch(body.file):
        raise AppError("DATASET_INVALID")
    path = service.file_in(profile, "datasets/weights.json")
    try:
        weights = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        weights = {}
    weights = {k: v for k, v in (weights if isinstance(weights, dict) else {}).items() if k != body.file}
    if body.times > 1:
        weights[body.file] = body.times
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(weights), encoding="utf-8")
    return service.dataset_summary(profile)


@router.get("/api/myai/{ai_id}/dataset/export")
def export_dataset(ai_id: str, session: SessionDep, format: Literal["jsonl", "csv"] = "jsonl") -> Response:
    """Every source file as one file: JSONL (conversations as they are) or CSV for Excel (system,
    question, answer, file), to keep, edit and import again (Import a file)."""
    import csv
    import io

    profile = _get(session, ai_id)
    folder = Path(profile.folder) / service.SOURCE_DIR
    rows = []
    for path in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                record = json.loads(line)
                messages = record["messages"]
            except (ValueError, KeyError, TypeError):
                continue
            rows.append((path.name, record, messages))
    name = f"{profile.slug}-data"
    if format == "jsonl":
        records = [{**r, "meta": {**(r.get("meta") or {}), "file": f}} for f, r, _ in rows]
        lines = [json.dumps(r, ensure_ascii=False) for r in records]
        body = "".join(line + "\n" for line in lines)
        media, filename = "application/x-ndjson", f"{name}.jsonl"
    else:
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["system", "question", "answer", "file"])
        for f, _, messages in rows:
            system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
            question = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
            answer = messages[-1].get("content", "") if messages and messages[-1].get("role") == "assistant" else ""
            writer.writerow([system, question, answer, f])
        body = "\ufeff" + out.getvalue()  # a BOM: Excel reads it as UTF-8 (Lao and Thai)
        media, filename = "text/csv", f"{name}.csv"
    return Response(
        body.encode("utf-8"), media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


@router.get("/api/myai/{ai_id}/dataset/health")
def dataset_health(ai_id: str, session: SessionDep) -> dict:
    """The AI's data as a whole: amount, answer languages and lengths, repeats, short answers."""
    from ..services import data_health

    return data_health.health(Path(_get(session, ai_id).folder))


@router.post("/api/myai/{ai_id}/dataset/dedupe")
def dedupe_dataset(ai_id: str, session: SessionDep) -> dict:
    """Remove the conversations that are exactly the same as one before them (the first is kept)."""
    from ..services import data_backups, data_health

    profile = _get(session, ai_id)
    if not data_health.duplicates(Path(profile.folder)):
        return {"removed": 0, "backup": None, "summary": service.dataset_summary(profile)}
    backup = data_backups.take(Path(profile.folder), "dedupe")  # Undo puts it back
    removed = data_health.dedupe(Path(profile.folder))
    return {"removed": removed, "backup": backup, "summary": service.dataset_summary(profile)}


@router.get("/api/myai/{ai_id}/dataset/backups")
def dataset_backups(ai_id: str, session: SessionDep) -> list[dict]:
    """Copies of the data taken before changes to many rows at once, newest first."""
    from ..services import data_backups

    return data_backups.list_all(Path(_get(session, ai_id).folder))


@router.post("/api/myai/{ai_id}/dataset/backups/{name}/restore")
def restore_dataset_backup(ai_id: str, name: str, session: SessionDep) -> dict:
    """Put a copy of the data back (the data as it is now is copied first)."""
    from ..services import data_backups

    profile = _get(session, ai_id)
    undo = data_backups.restore(Path(profile.folder), name)
    return {"backup": undo, "summary": service.dataset_summary(profile)}


@router.delete("/api/myai/{ai_id}/dataset/lock")
def unlock_split(ai_id: str, session: SessionDep) -> dict:
    """Forget the locked validation and test questions: the next locked run makes a new split."""
    profile = _get(session, ai_id)
    service.file_in(profile, "datasets/locked_split.json").unlink(missing_ok=True)
    return service.dataset_summary(profile)


@router.delete("/api/myai/{ai_id}/dataset/files/{name}")
def remove_dataset_file(ai_id: str, name: str, session: SessionDep) -> dict:
    from ..services import data_backups

    profile = _get(session, ai_id)
    data_backups.take(Path(profile.folder), "remove_file")
    service.remove_source(profile, name)
    return service.dataset_summary(profile)
