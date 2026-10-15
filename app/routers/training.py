"""In-app training (PHASE9.md item 56): start, follow and stop the one training job, check the
training environment, and list an AI's runs. The work is done by services/training.py."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from ..db import get_engine
from ..errors import AppError
from ..models import AIProfile, AIVersion, Chat
from ..providers import get_provider
from ..services import myai as myai_service
from ..services import setup_tasks, training_catalog, training_risks
from ..services import training as service
from . import settings as settings_router
from .deps import SessionDep

router = APIRouter()


class TrainBody(BaseModel):
    base_model: str = Field(max_length=200)  # Hugging Face repository, e.g. unsloth/Qwen2.5-0.5B-Instruct
    max_steps: int = Field(default=-1, ge=-1, le=100_000)
    epochs: float = Field(default=1.0, gt=0, le=20)
    max_seq_length: int = Field(default=512, ge=128, le=8192)
    lora_r: int = Field(default=16, ge=4, le=128)
    learning_rate: float = Field(default=2e-4, gt=0, le=0.01)
    unload_models: bool = True
    resume_run: str | None = None
    from_run: str | None = None  # start from this finished run's adapter (train it further)
    # the risks shown before training were read and accepted ("start anyway")
    confirm_risks: bool = False


def _manager(request: Request) -> service.TrainingManager:
    return request.app.state.training


def _profile(session: Session, ai_id: str) -> AIProfile:
    profile = session.get(AIProfile, ai_id)
    if profile is None:
        raise AppError("AI_NOT_FOUND", 404, ai_id=ai_id)
    return profile


@router.get("/api/training")
def status(request: Request, session: SessionDep) -> dict:
    python = service.train_python(settings_router.read_all(session))
    job = _manager(request).job
    return {
        "job": job.to_dict() if job else None,
        "python": str(python),
        "python_found": python.is_file(),
        "llama_cpp": service.llama_cpp_dir() is not None,
        # below this final training loss a run has most likely learned its data by heart
        "memorized_loss": training_risks.MEMORIZED_LOSS,
    }


@router.post("/api/training/doctor")
async def doctor(session: SessionDep) -> dict:
    """The training environment's own check (GPU, CUDA, bf16, VRAM, disk, libraries). Before that
    environment exists, the app's own Python runs it: the GPU part still tells a first-time user
    whether this PC can train."""
    python = service.train_python(settings_router.read_all(session))
    if not python.is_file():
        python = Path(sys.executable)

    def run() -> str:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        out = subprocess.run(
            [str(python), "-m", "training.doctor"],
            cwd=str(service.BACKEND_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            creationflags=flags,
        )
        return out.stdout

    for line in (await asyncio.to_thread(run)).splitlines():
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "doctor":
                return event
    raise AppError("TRAINING_ENV_MISSING", 409, path=str(python))


def _risks(session: Session, profile: AIProfile, body: TrainBody) -> dict[str, Any]:
    """The run's risks, from the AI's data and the form (a resumed run continues: none)."""
    if body.resume_run:
        return {"risks": []}
    values = settings_router.read_all(session)
    folder = Path(profile.folder)
    from_loss = None
    if body.from_run:
        run = next((r for r in service.runs(folder) if r["run"] == body.from_run), None)
        from_loss = (run or {}).get("metrics", {}).get("train_loss")
    return training_risks.assess(
        myai_service.dataset_summary(profile)["records"],
        max_steps=body.max_steps,
        epochs=body.epochs,
        base_model=body.base_model,
        min_records=int(values["training.min_records"]),
        max_passes=float(values["training.max_passes"]),
        from_run_loss=from_loss,
    )


@router.post("/api/myai/{ai_id}/train/check")
def check(ai_id: str, body: TrainBody, session: SessionDep) -> dict:
    """What this run would do to the data, and its risks, before it starts."""
    return _risks(session, _profile(session, ai_id), body)


@router.post("/api/myai/{ai_id}/train")
async def start(ai_id: str, body: TrainBody, request: Request, session: SessionDep) -> dict:
    profile = _profile(session, ai_id)
    risks = _risks(session, profile, body)["risks"]
    if risks and not body.confirm_risks:
        raise AppError("TRAINING_RISKS_UNCONFIRMED", 409, codes=[r["code"] for r in risks])
    values = settings_router.read_all(session)
    folder = Path(profile.folder)
    inputs = sorted((folder / myai_service.SOURCE_DIR).glob("*.jsonl")) if folder.is_dir() else []
    exclude = myai_service.write_eval_exclude(session, profile)
    providers = [get_provider(name, session) for name in ("lmstudio", "ollama")]

    async def unload() -> None:
        # the app's own GPU users too: a voice engine (Voices) and Whisper; they start again when used
        request.app.state.voice_engines.shutdown()
        await asyncio.to_thread(request.app.state.whisper.unload)
        for provider in providers:
            try:
                for model in await provider.list_loaded():
                    await provider.unload(model)
            except AppError:
                pass  # not running, or cannot list: nothing of it holds VRAM we can free

    async def register(run: str) -> dict[str, Any]:
        from .myai import register_run

        with Session(get_engine()) as s:
            return await register_run(s, _profile(s, ai_id), run)

    params = service.TrainParams(
        **body.model_dump(exclude={"confirm_risks"}), responses_only=training_catalog.responses_only(body.base_model)
    )
    job = _manager(request).start(profile, service.train_python(values), params, inputs, exclude, unload, register)
    return job.to_dict()


@router.post("/api/training/stop")
def stop(request: Request) -> dict:
    job = _manager(request).stop()
    return {"job": job.to_dict() if job else None}


def _estimate_b(weights_bytes: Any) -> float | None:
    """Billions of parameters, guessed from the weights' size at 2 bytes each (bf16 / fp16, how
    most models are published); a rough guide, shown as an estimate."""
    return round(weights_bytes / 2e9, 1) if isinstance(weights_bytes, int) and weights_bytes > 0 else None


@router.get("/api/training/base-models")
async def base_models(request: Request) -> list[dict]:
    """Base models to train from, checked on Hugging Face (license tag, size), each with its size
    on disk if already downloaded; then other chat models found in the Hugging Face cache."""
    have = await asyncio.to_thread(training_catalog.downloaded)
    listed = [
        {k: v for k, v in m.items() if k != "template"}
        | {"answers_only": bool(m["template"]), "downloaded_bytes": have.get(m["repo"])}
        for m in training_catalog.BASE_MODELS
    ]
    known = {m["repo"] for m in training_catalog.BASE_MODELS}
    # originals of the GGUF models downloaded for chat (found earlier on the user's request)
    found = training_catalog.load_originals(request.app.state.cfg.data_dir).get("items", [])
    originals = []
    for o in found:
        repo = o.get("original")
        if o.get("status") != "trainable" or not repo or repo in known or repo in {x["repo"] for x in originals}:
            continue
        originals.append(
            {
                "repo": repo,
                "params_b": _estimate_b(o.get("weights_bytes")),
                "params_estimated": True,
                "license": o.get("license"),
                "note": "original",
                "answers_only": False,
                "downloaded_bytes": have.get(repo),
                "from_gguf": o.get("gguf"),
                "weights_bytes": o.get("weights_bytes"),
                "gated": bool(o.get("gated")),
            }
        )
    known |= {x["repo"] for x in originals}
    extra = [
        {
            "repo": repo,
            "params_b": None,
            "license": None,
            "note": "downloaded",
            "answers_only": False,
            "downloaded_bytes": size,
        }
        for repo, size in sorted(have.items())
        if repo not in known
    ]
    return listed + originals + extra


@router.get("/api/training/originals")
def originals(request: Request) -> dict:
    """What the last lookup found (kept on this PC; no network)."""
    return training_catalog.load_originals(request.app.state.cfg.data_dir)


@router.post("/api/training/originals")
async def find_originals(request: Request) -> dict:
    """Look up on Hugging Face the original of each GGUF model in LM Studio's folder (the model it
    was made from, which can be trained when it has safetensors weights). Only on request."""
    from ..models import now
    from ..system import _lmstudio_folder

    ggufs = training_catalog.lmstudio_ggufs(_lmstudio_folder())
    items = await asyncio.to_thread(training_catalog.find_originals, ggufs, training_catalog.hf_fetch)
    return training_catalog.save_originals(request.app.state.cfg.data_dir, items, now().isoformat())


@router.get("/api/training/setup")
def setup_status(request: Request, session: SessionDep) -> dict:
    """What a first-time user still needs before training, and the setup task being run."""
    python = service.train_python(settings_router.read_all(session))
    task = request.app.state.setup.current
    return {
        "python": str(python),
        "python_found": python.is_file(),
        "llama_cpp": service.llama_cpp_dir() is not None,
        "visual_cpp": setup_tasks.visual_cpp(),
        "base_python": setup_tasks.python_spec(),
        "tools_folder": str(service.tools_root()),
        "legacy": [str(p) for p in service.legacy_tools()],  # set up next to the code before: move them
        "git": shutil.which("git") is not None,
        "task": task.to_dict() if task else None,
    }


class SetupBody(BaseModel):
    cuda: str = Field(default="cu126", max_length=10)


@router.post("/api/training/setup/{task}")
async def run_setup(task: str, body: SetupBody, request: Request) -> dict:
    """Run one prepared setup step (the training environment, or llama.cpp for GGUF export)."""
    if task not in setup_tasks.TASKS:
        raise AppError("TRAINING_INVALID", 404, field="task")
    if request.app.state.training.busy():
        raise AppError("TRAINING_BUSY", 409)
    return request.app.state.setup.start(task, body.cuda).to_dict()


@router.post("/api/training/setup-stop")
def stop_setup(request: Request) -> dict:
    task = request.app.state.setup.stop()
    return {"task": task.to_dict() if task else None}


@router.get("/api/myai/{ai_id}/runs")
def list_runs(ai_id: str, session: SessionDep) -> list[dict]:
    """Each run, with: memorized (its final training loss is near zero: it most likely learned
    its data by heart) and evaluated (its trained version was in a finished run of the AI's
    evaluation set)."""
    from ..models import EvalRun

    profile = _profile(session, ai_id)
    tested: set[str] = set()
    if profile.eval_set_id:
        for e in session.exec(select(EvalRun).where(EvalRun.set_id == profile.eval_set_id)):
            if e.status == "finished":
                tested |= {m.get("model") for m in json.loads(e.models_json or "[]") if isinstance(m, dict)}
    deployed = {}
    for v in session.exec(select(AIVersion).where(AIVersion.ai_id == ai_id)):
        cfg = json.loads(v.config_json or "{}")
        if cfg.get("run") and cfg.get("deploy_model"):
            deployed[cfg["run"]] = cfg["deploy_model"]
    out = []
    for r in service.runs(Path(profile.folder)):
        loss = r["metrics"].get("train_loss")
        model = deployed.get(r["run"])
        memorized = loss is not None and loss < training_risks.MEMORIZED_LOSS
        out.append({**r, "memorized": memorized, "evaluated": bool(model and model in tested) if model else None})
    return out


def _run_versions(session: Session, ai_id: str, sha: str | None, run: str) -> list[AIVersion]:
    """The trained version registered from this run (not one from another run that happens to
    have the very same file)."""
    if not sha:
        return []
    rows = session.exec(select(AIVersion).where(AIVersion.ai_id == ai_id, AIVersion.sha256 == sha))
    return [v for v in rows if json.loads(v.config_json or "{}").get("run") == run]


@router.get("/api/myai/{ai_id}/runs/{run}/delete-preview")
def delete_run_preview(ai_id: str, run: str, session: SessionDep) -> dict:
    profile = _profile(session, ai_id)
    parts = service.run_parts(Path(profile.folder), run)
    ids = [v.id for v in _run_versions(session, ai_id, parts["sha256"], run)]
    chats = session.exec(select(Chat.id).where(Chat.ai_version_id.in_(ids))).all() if ids else []  # type: ignore[union-attr]
    return {
        "bytes": parts["bytes"],
        "gguf": parts["paths"]["gguf"].name if parts["paths"]["gguf"] else None,
        "registered": bool(ids),
        "chats": len(chats),
    }


@router.delete("/api/myai/{ai_id}/runs/{run}")
async def delete_run(ai_id: str, run: str, request: Request, session: SessionDep) -> dict:
    """Delete one training run: its GGUF (so LM Studio no longer lists it), its training folder
    and its version record, and its trained version in the app. Chats that used that version
    move to the newest trained version left, or back to a plain chat if none is left."""
    profile = _profile(session, ai_id)
    job = _manager(request).job
    if _manager(request).busy() and job and job.ai_id == ai_id and job.run == run:
        raise AppError("TRAINING_BUSY", 409)
    parts = service.run_parts(Path(profile.folder), run)
    # LM Studio keeps a loaded model's file open: unload this AI's models first
    try:
        lmstudio = get_provider("lmstudio", session)
        slug = Path(profile.folder).name
        for key in await lmstudio.list_loaded():
            if slug in key:
                await lmstudio.unload(key)
    except AppError:
        pass  # not running: nothing holds the file
    freed = await asyncio.to_thread(service.delete_run_files, parts)
    gone = _run_versions(session, ai_id, parts["sha256"], run)
    for v in gone:
        session.delete(v)
    session.flush()
    moved = 0
    if gone:
        replacement = myai_service.latest_trained(session, ai_id)
        target = json.loads(replacement.config_json) if replacement else None
        for chat in session.exec(select(Chat).where(Chat.ai_version_id.in_([v.id for v in gone]))):  # type: ignore[union-attr]
            if replacement and target and target.get("deploy_model"):
                chat.ai_version_id = replacement.id
                chat.provider, chat.model = target["deploy_provider"], target["deploy_model"]
            else:
                chat.ai_id = chat.ai_version_id = None
                chat.model = None  # its model is gone: the user picks one
            session.add(chat)
            moved += 1
    session.commit()
    from .myai import refresh_deploys

    await refresh_deploys(session, profile)  # the files left may now have other names in LM Studio
    myai_service.write_manifest(session, profile)
    return {"deleted": run, "bytes": freed, "chats_moved": moved}
