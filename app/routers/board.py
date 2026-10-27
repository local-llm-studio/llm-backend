"""Training board: the runs of every My AI in one place, and each run's chart history, to compare
them (and the run being trained, live)."""

import json
from pathlib import Path

from fastapi import APIRouter, Request
from sqlmodel import select

from ..errors import AppError
from ..models import AIProfile
from ..services import training as service
from .deps import SessionDep

router = APIRouter()


@router.get("/api/board/runs")
def board_runs(session: SessionDep) -> list[dict]:
    """Every run of every AI, newest first within each AI, with the AI it belongs to."""
    out = []
    for profile in session.exec(select(AIProfile).order_by(AIProfile.name)):
        folder = Path(profile.folder)
        if not folder.is_dir():
            continue
        for r in service.runs(folder):
            out.append({**r, "ai_id": profile.id, "ai_name": profile.name})
    return out


@router.get("/api/board/runs/{ai_id}/{run}/history")
def board_history(ai_id: str, run: str, request: Request, session: SessionDep) -> dict:
    """The run's chart points: from the job being trained now (live), else from its job.json."""
    if not service.RUN.match(run):
        raise AppError("TRAINING_INVALID", field="run")
    profile = session.get(AIProfile, ai_id)
    if profile is None:
        raise AppError("AI_NOT_FOUND", 404, ai_id=ai_id)
    job = request.app.state.training.job
    if job is not None and job.ai_id == ai_id and job.run == run and job.status in ("running", "stopping"):
        return {"history": job.history, "live": True}
    path = Path(profile.folder) / "training" / run / "job.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    history = [p for p in (saved.get("history") if isinstance(saved, dict) else None) or [] if isinstance(p, dict)]
    if not history:
        history = _from_checkpoint(path.parent / "checkpoints")
    return {"history": history, "live": False}


def _from_checkpoint(folder: Path) -> list[dict]:
    """A run without the app's job file (e.g. one stopped before it was written): the trainer's
    own log in its newest checkpoint (trainer_state.json, written by the Hugging Face trainer)."""

    def step_of(p: Path) -> int:
        tail = p.name.rsplit("-", 1)[-1]
        return int(tail) if tail.isdigit() else -1

    newest = max(folder.glob("checkpoint-*"), key=step_of, default=None) if folder.is_dir() else None
    if newest is None:
        return []
    try:
        state = json.loads((newest / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    history: list[dict] = []
    for event in state.get("log_history") or [] if isinstance(state, dict) else []:
        if isinstance(event, dict):
            history = service.add_point(history, event)
    return history
