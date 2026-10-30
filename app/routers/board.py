"""Training board: the runs of every My AI in one place, and each run's chart history, to compare
them (and the run being trained, live)."""

import json
from pathlib import Path

from fastapi import APIRouter, Request
from sqlmodel import col, select

from ..errors import AppError
from ..models import AIProfile, AIVersion, EvalResult, EvalRun
from ..services import training as service
from ..services import training_risks
from .deps import SessionDep

router = APIRouter()


@router.get("/api/board/runs")
def board_runs(session: SessionDep) -> list[dict]:
    """Every run of every AI, newest first within each AI, with the AI it belongs to and its
    latest result on the AI's evaluation set (when one was run)."""
    out = []
    for profile in session.exec(select(AIProfile).order_by(AIProfile.name)):
        folder = Path(profile.folder)
        if not folder.is_dir():
            continue
        names = _model_names(session, profile)
        for r in service.runs(folder):
            evaluation = _latest_eval(session, profile.eval_set_id, names.get(r["run"], set()))
            loss = (r.get("metrics") or {}).get("train_loss")
            memorized = isinstance(loss, (int, float)) and loss < training_risks.MEMORIZED_LOSS
            out.append({**r, "ai_id": profile.id, "ai_name": profile.name, "eval": evaluation, "memorized": memorized})
    return out


@router.get("/api/board/runs/{ai_id}/{run}/answers")
def board_answers(ai_id: str, run: str, session: SessionDep) -> dict:
    """What the run answered: its quick test (each answer with its problems) and, when it was
    asked at every checkpoint, the answers of its newest checkpoint."""
    if not service.RUN.match(run):
        raise AppError("TRAINING_INVALID", field="run")
    profile = session.get(AIProfile, ai_id)
    if profile is None:
        raise AppError("AI_NOT_FOUND", 404, ai_id=ai_id)
    run_dir = Path(profile.folder) / "training" / run
    try:
        quick = json.loads((run_dir / "quick-test.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        quick = None
    samples = service.samples(Path(profile.folder), run)
    return {
        "quick": quick.get("answers") if isinstance(quick, dict) else None,
        "samples": samples[-1] if samples else None,
    }


def _model_names(session, profile: AIProfile) -> dict[str, set[str]]:
    """The names each run's model was evaluated under: where it was deployed (LM Studio or
    Ollama), and its file name (the built-in engine), its smaller copies' included."""
    names: dict[str, set[str]] = {}
    for v in session.exec(select(AIVersion).where(AIVersion.ai_id == profile.id)):
        cfg = json.loads(v.config_json or "{}")
        if cfg.get("run") and cfg.get("deploy_model"):
            names.setdefault(str(cfg["run"]), set()).add(str(cfg["deploy_model"]))
    for record in (Path(profile.folder) / "versions").glob("*/version.json"):
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("file"):
            continue
        stem = Path(str(data["file"])).stem
        for run in {data.get("run"), data.get("from_run")} - {None}:
            names.setdefault(str(run), set()).add(stem)
    return names


def _latest_eval(session, set_id: str | None, names: set[str]) -> dict | None:
    """Ratings and the automatic score of the newest finished evaluation of one of these names."""
    if not set_id or not names:
        return None
    rows = session.exec(
        select(EvalRun.id, EvalRun.finished_at, EvalResult.manual_rating, EvalResult.auto_score)
        .join(EvalResult, EvalResult.run_id == EvalRun.id)  # type: ignore[arg-type]
        .where(EvalRun.set_id == set_id, EvalRun.status == "done", col(EvalResult.model).in_(names))
        .order_by(col(EvalRun.finished_at).desc())
    ).all()
    if not rows:
        return None
    newest = rows[0][0]
    mine = [r for r in rows if r[0] == newest]
    autos = [r[3] for r in mine if r[3] is not None]
    return {
        "answers": len(mine),
        "good": sum(r[2] == "good" for r in mine),
        "ok": sum(r[2] == "ok" for r in mine),
        "bad": sum(r[2] == "bad" for r in mine),
        "auto": sum(autos) / len(autos) if autos else None,
        "at": mine[0][1].isoformat() if mine[0][1] else None,
    }


@router.get("/api/board/runs/{ai_id}/{run}/history")
def board_history(ai_id: str, run: str, request: Request, session: SessionDep) -> dict:
    """The run's chart points and the last lines of its scripts' output: from the job being
    trained now (live), else from its job.json (to look back at a finished run)."""
    if not service.RUN.match(run):
        raise AppError("TRAINING_INVALID", field="run")
    profile = session.get(AIProfile, ai_id)
    if profile is None:
        raise AppError("AI_NOT_FOUND", 404, ai_id=ai_id)
    job = request.app.state.training.job
    if job is not None and job.ai_id == ai_id and job.run == run and job.status in ("running", "stopping"):
        return {"history": job.history, "live": True, "log": job.log}
    path = Path(profile.folder) / "training" / run / "job.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    history = [p for p in (saved.get("history") if isinstance(saved, dict) else None) or [] if isinstance(p, dict)]
    if not history:
        history = _from_checkpoint(path.parent / "checkpoints")
    log = saved.get("log") if isinstance(saved, dict) else None
    return {"history": history, "live": False, "log": [x for x in log or [] if isinstance(x, str)]}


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
