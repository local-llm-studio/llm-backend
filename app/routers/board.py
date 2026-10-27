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
    history = saved.get("history") if isinstance(saved, dict) else None
    return {"history": [p for p in history or [] if isinstance(p, dict)], "live": False}
