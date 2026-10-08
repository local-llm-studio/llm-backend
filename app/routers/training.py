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
from sqlmodel import Session

from ..db import get_engine
from ..errors import AppError
from ..models import AIProfile
from ..providers import get_provider
from ..services import myai as myai_service
from ..services import setup_tasks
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


@router.post("/api/myai/{ai_id}/train")
async def start(ai_id: str, body: TrainBody, request: Request, session: SessionDep) -> dict:
    profile = _profile(session, ai_id)
    values = settings_router.read_all(session)
    folder = Path(profile.folder)
    inputs = sorted((folder / myai_service.SOURCE_DIR).glob("*.jsonl")) if folder.is_dir() else []
    exclude = myai_service.write_eval_exclude(session, profile)
    providers = [get_provider(name, session) for name in ("lmstudio", "ollama")]

    async def unload() -> None:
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

    params = service.TrainParams(**body.model_dump())
    job = _manager(request).start(profile, service.train_python(values), params, inputs, exclude, unload, register)
    return job.to_dict()


@router.post("/api/training/stop")
def stop(request: Request) -> dict:
    job = _manager(request).stop()
    return {"job": job.to_dict() if job else None}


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
    return service.runs(Path(_profile(session, ai_id).folder))
