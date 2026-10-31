"""A training run started later, at a time the user chose (e.g. at night, when the PC is free).

One at a time, kept in DATA_DIR/training-schedule.json so it survives a restart. It starts only
while the app runs. If the app was closed at that time, or another run was still training an hour
later, it is marked missed: a run never starts by surprise long after the time that was chosen.
Its risks are checked when it is scheduled and again when it starts.
"""

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel
from sqlmodel import Session

from ..db import get_engine
from ..errors import AppError
from .deps import SessionDep
from .training import TrainBody, _begin, _profile, check_risks

log = logging.getLogger(__name__)
router = APIRouter()

FILE = "training-schedule.json"
GRACE = timedelta(hours=1)  # this late (app closed, or another run still training): missed
AHEAD = timedelta(days=7)  # the latest time that can be chosen
CHECK_EVERY = 30.0  # seconds


class ScheduleBody(BaseModel):
    train: TrainBody
    at: datetime  # with its time zone (the browser sends UTC)


def read(app) -> dict[str, Any] | None:  # noqa: ANN001
    try:
        data = json.loads((app.state.cfg.data_dir / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write(app, data: dict[str, Any]) -> None:  # noqa: ANN001
    path = app.state.cfg.data_dir / FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


@router.get("/api/training/schedule")
def get_schedule(request: Request) -> dict:
    return {"schedule": read(request.app)}


@router.put("/api/myai/{ai_id}/train/schedule")
def set_schedule(ai_id: str, body: ScheduleBody, request: Request, session: SessionDep) -> dict:
    """Start this run at `at` (replaces the one scheduled before)."""
    if body.at.tzinfo is None:
        raise AppError("TRAINING_INVALID", field="at")
    now = datetime.now(UTC)
    if not now < body.at <= now + AHEAD:
        raise AppError("TRAINING_INVALID", field="at")
    if body.train.resume_run:
        raise AppError("TRAINING_INVALID", field="resume_run")  # resume now, from the runs list
    profile = _profile(session, ai_id)
    check_risks(session, profile, body.train)
    data = {
        "ai_id": profile.id,
        "ai_name": profile.name,
        "at": body.at.astimezone(UTC).isoformat(),
        "train": body.train.model_dump(),
        "status": "waiting",  # waiting | started | missed | failed
        "created_at": now.isoformat(),
    }
    _write(request.app, data)
    return {"schedule": data}


@router.delete("/api/training/schedule")
def cancel_schedule(request: Request) -> dict:
    """Cancel the scheduled run, or forget how the last one went."""
    (request.app.state.cfg.data_dir / FILE).unlink(missing_ok=True)
    return {"schedule": None}


def run_once(app, now: datetime | None = None) -> dict[str, Any] | None:  # noqa: ANN001
    """Start the scheduled run when it is due (on the event loop: training starts a task)."""
    data = read(app)
    if not data or data.get("status") != "waiting":
        return None
    now = now or datetime.now(UTC)
    at = datetime.fromisoformat(data["at"])
    if now < at:
        return None
    if now - at > GRACE:
        data.update(status="missed")
    elif app.state.training.busy():
        return None  # another run is training: wait for it, up to GRACE
    else:
        try:
            with Session(get_engine()) as s:
                job = _begin(data["ai_id"], TrainBody(**data["train"]), SimpleNamespace(app=app), s)
            data.update(status="started", run=job.run, started_at=now.isoformat())
        except AppError as e:
            data.update(status="failed", error={"code": e.code, "params": e.params})
    _write(app, data)
    return data


async def scheduled_training(app, every: float = CHECK_EVERY) -> None:  # noqa: ANN001
    while True:
        try:
            run_once(app)
        except Exception:
            log.exception("Scheduled training failed")
        await asyncio.sleep(every)
