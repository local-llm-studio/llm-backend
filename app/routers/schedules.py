"""Scheduled prompts (PHASE12.md item 98): create, list, change, delete, run now."""

import asyncio
import re

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, field_validator
from sqlmodel import col, select

from ..errors import AppError
from ..models import Schedule
from ..providers import PROVIDERS
from ..services import schedules as service
from .deps import SessionDep

router = APIRouter()

MAX_SCHEDULES = 50


class ScheduleBody(BaseModel):
    title: str = Field(min_length=1, max_length=80)
    prompt: str = Field(min_length=1, max_length=8000)
    every: str = Field(pattern="^(hourly|daily|weekly)$")
    at_time: str = "08:00"
    weekday: int = Field(default=0, ge=0, le=6)
    provider: str
    model: str = Field(min_length=1, max_length=300)
    use_web: bool = True
    enabled: bool = True

    @field_validator("at_time")
    @classmethod
    def _time(cls, v: str) -> str:
        m = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)", v)
        if not m:
            raise ValueError("HH:MM")
        return v

    @field_validator("title", "prompt")
    @classmethod
    def _text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("empty")
        return v.strip()


def _dict(s: Schedule) -> dict:
    return {
        "id": s.id,
        "title": s.title,
        "prompt": s.prompt,
        "every": s.every,
        "at_time": s.at_time,
        "weekday": s.weekday,
        "provider": s.provider,
        "model": s.model,
        "use_web": s.use_web,
        "enabled": s.enabled,
        "chat_id": s.chat_id,
        "last_run": s.last_run.isoformat() if s.last_run else None,
        "last_error": s.last_error,
    }


def _get(session, schedule_id: str) -> Schedule:
    s = session.get(Schedule, schedule_id)
    if s is None:
        raise AppError("SCHEDULE_NOT_FOUND", 404, schedule_id=schedule_id)
    return s


def _check(body: ScheduleBody) -> None:
    if body.provider not in PROVIDERS:
        raise AppError("UNKNOWN_PROVIDER", provider=body.provider)


@router.get("/api/schedules")
def list_schedules(session: SessionDep) -> list[dict]:
    return [_dict(s) for s in session.exec(select(Schedule).order_by(col(Schedule.created_at)))]


@router.post("/api/schedules")
def create_schedule(body: ScheduleBody, session: SessionDep) -> dict:
    _check(body)
    if len(session.exec(select(Schedule.id)).all()) >= MAX_SCHEDULES:
        raise AppError("SCHEDULES_FULL", 409, limit=MAX_SCHEDULES)
    s = Schedule(**body.model_dump())
    session.add(s)
    session.commit()
    session.refresh(s)
    return _dict(s)


@router.put("/api/schedules/{schedule_id}")
def update_schedule(schedule_id: str, body: ScheduleBody, session: SessionDep) -> dict:
    _check(body)
    s = _get(session, schedule_id)
    for k, v in body.model_dump().items():
        setattr(s, k, v)
    session.add(s)
    session.commit()
    session.refresh(s)
    return _dict(s)


@router.delete("/api/schedules/{schedule_id}")
def delete_schedule(schedule_id: str, session: SessionDep) -> dict:
    session.delete(_get(session, schedule_id))
    session.commit()
    return {"deleted": schedule_id}


@router.post("/api/schedules/{schedule_id}/run")
async def run_now(schedule_id: str, request: Request, session: SessionDep) -> dict:
    """Start the prompt now in the background; its chat shows the answer when it is written."""
    s = _get(session, schedule_id)
    service.ensure_chat(session, s)
    session.refresh(s)
    request.app.state.schedule_runs.add(asyncio.create_task(service.run_one(request.app, schedule_id)))
    return _dict(s)
