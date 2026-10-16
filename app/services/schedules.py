"""Scheduled prompts (PHASE12.md item 98; threat model T-18).

A due prompt is sent to its own chat through the app's own message route (in-process, the same
way the app itself sends a message), so it gets the normal pipeline (answer style, web search
when the schedule has it on) and no agent tools: the chat never has Agent mode on.

Runs only while the app runs. A time missed by more than GRACE (the PC was off) is skipped, not
caught up.
"""

import json
import logging
from datetime import UTC, datetime, timedelta

import httpx
from sqlmodel import Session, select

from ..db import get_engine
from ..models import Chat, Schedule, now

log = logging.getLogger(__name__)

GRACE = timedelta(minutes=60)
CHECK_SECONDS = 60.0
RUN_TIMEOUT = 1800.0  # one reply on a slow model


def _local(d: datetime) -> datetime:
    return (d if d.tzinfo else d.replace(tzinfo=UTC)).astimezone()


def latest_slot(s: Schedule, at: datetime) -> datetime:
    """The most recent time the schedule was meant to run, at or before `at` (aware)."""
    local = _local(at)
    if s.every == "hourly":
        return local.replace(minute=0, second=0, microsecond=0)
    hh, mm = (int(x) for x in s.at_time.split(":"))
    slot = local.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if s.every == "daily":
        return slot if slot <= local else slot - timedelta(days=1)
    slot -= timedelta(days=(slot.weekday() - s.weekday) % 7)
    return slot if slot <= local else slot - timedelta(days=7)


def is_due(s: Schedule, at: datetime) -> bool:
    if not s.enabled:
        return False
    slot = latest_slot(s, at)
    since = _local(s.last_run or s.created_at)
    return slot > since and _local(at) - slot <= GRACE


def ensure_chat(session: Session, s: Schedule) -> Chat:
    chat = session.get(Chat, s.chat_id) if s.chat_id else None
    if chat is None:
        chat = Chat(title=f"⏰ {s.title}", title_auto=False, provider=s.provider, model=s.model, agent_mode=False)
        session.add(chat)
        session.flush()
        s.chat_id = chat.id
    chat.provider, chat.model, chat.use_web, chat.agent_mode = s.provider, s.model, s.use_web, False
    session.add(chat)
    session.add(s)
    session.commit()
    return chat


async def run_one(app, schedule_id: str) -> str | None:
    """Send the prompt; returns the error code, or None when the answer was written."""
    with Session(get_engine()) as session:
        s = session.get(Schedule, schedule_id)
        if s is None:
            return "SCHEDULE_NOT_FOUND"
        chat_id, prompt = ensure_chat(session, s).id, s.prompt
        s.last_run = now()
        session.add(s)
        session.commit()
    error = None
    port = getattr(app.state, "port", 8765)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url=f"http://127.0.0.1:{port}", timeout=RUN_TIMEOUT
        ) as c:
            async with c.stream("POST", f"/api/chats/{chat_id}/messages", json={"content": prompt}) as r:
                if r.status_code != 200:
                    body = json.loads(await r.aread() or b"{}")
                    error = (body.get("error") or {}).get("code", f"HTTP_{r.status_code}")
                else:
                    event = ""
                    async for line in r.aiter_lines():
                        if line.startswith("event: "):
                            event = line[7:]
                        elif line.startswith("data: ") and event == "error":
                            error = json.loads(line[6:]).get("code", "UNKNOWN")
    except Exception:  # noqa: BLE001 - kept on the schedule, shown in Settings
        log.exception("Scheduled prompt %s failed", schedule_id)
        error = "SCHEDULE_FAILED"
    with Session(get_engine()) as session:
        s = session.get(Schedule, schedule_id)
        if s is not None:
            s.last_error = error
            session.add(s)
            session.commit()
    return error


async def run_due(app, at: datetime | None = None) -> list[str]:
    at = at or now()
    with Session(get_engine()) as session:
        due = [s.id for s in session.exec(select(Schedule)) if is_due(s, at)]
    for schedule_id in due:  # one at a time: one model on a small GPU
        await run_one(app, schedule_id)
    return due


async def scheduled_prompts(app, every: float = CHECK_SECONDS) -> None:
    import asyncio

    while True:
        try:
            await run_due(app)
        except Exception:
            log.exception("Scheduled prompts check failed")
        await asyncio.sleep(every)
