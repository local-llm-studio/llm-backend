"""Usage stats, built only from what the chats already store.

Per model and per day: replies, token counts, average tokens/sec and duration, errors, and the
answers rated good and bad (👍/👎 in chats; "Clear stats" leaves the ratings). Nothing
new is recorded for this page. "Clear stats" blanks the timing and token columns of replies;
the chats themselves stay.
"""

import csv
import io
from datetime import UTC, date, datetime, time, timedelta

from fastapi import APIRouter
from sqlalchemy import case, func
from sqlmodel import col, select, update

from ..errors import AppError
from ..models import Message
from .deps import SessionDep

router = APIRouter()


def _local_midnight(d: date) -> datetime:
    """Start of a day on this PC's clock, as an aware datetime (stored times are UTC)."""
    return datetime.combine(d, time.min).astimezone().astimezone(UTC)


def _range(date_from: date | None, date_to: date | None):
    if date_from and date_to and date_from > date_to:
        raise AppError("INVALID_DATE_RANGE")
    where = [Message.role == "assistant", col(Message.status) != "streaming"]
    if date_from:
        where.append(Message.created_at >= _local_midnight(date_from))
    if date_to:
        where.append(Message.created_at < _local_midnight(date_to + timedelta(days=1)))
    return where


def _columns():
    return (
        func.count().label("replies"),
        func.sum(Message.prompt_tokens).label("prompt_tokens"),
        func.sum(Message.completion_tokens).label("completion_tokens"),
        func.avg(Message.tokens_per_sec).label("avg_tokens_per_sec"),
        func.avg(Message.duration_ms).label("avg_duration_ms"),
        func.sum(case((Message.status == "error", 1), else_=0)).label("errors"),
        func.sum(case((Message.rating == 1, 1), else_=0)).label("good"),
        func.sum(case((Message.rating == -1, 1), else_=0)).label("bad"),
    )


def _row(r) -> dict:
    d = dict(r._mapping)
    for k in ("avg_tokens_per_sec", "avg_duration_ms"):
        if d[k] is not None:
            d[k] = round(d[k], 1)
    for k in ("prompt_tokens", "completion_tokens", "errors", "good", "bad"):
        d[k] = d[k] or 0
    return d


def compute(session, date_from: date | None, date_to: date | None) -> dict:
    where = _range(date_from, date_to)
    model = func.coalesce(Message.model, "")
    provider = func.coalesce(Message.provider, "")
    per_model = session.exec(
        select(provider.label("provider"), model.label("model"), *_columns())
        .where(*where)
        .group_by(provider, model)
        .order_by(func.count().desc())
    ).all()
    day = func.date(Message.created_at, "localtime")  # days as on this PC's clock
    per_day = session.exec(select(day.label("day"), *_columns()).where(*where).group_by(day).order_by(day)).all()
    total = session.exec(select(*_columns()).where(*where)).one()
    return {
        "models": [_row(r) for r in per_model],
        "days": [_row(r) for r in per_day],
        "total": _row(total),
    }


@router.get("/api/stats")
def get_stats(session: SessionDep, date_from: date | None = None, date_to: date | None = None) -> dict:
    return compute(session, date_from, date_to)


@router.get("/api/stats/export")
def export_stats(session: SessionDep, date_from: date | None = None, date_to: date | None = None) -> dict:
    data = compute(session, date_from, date_to)
    out = io.StringIO()
    fields = ["replies", "prompt_tokens", "completion_tokens", "avg_tokens_per_sec", "avg_duration_ms", "errors"]
    fields += ["good", "bad"]
    w = csv.writer(out)
    w.writerow(["day", "provider", "model", *fields])
    for r in data["models"]:
        w.writerow(["", r["provider"], r["model"], *(r[f] for f in fields)])
    for r in data["days"]:
        w.writerow([r["day"], "", "", *(r[f] for f in fields)])
    return {"filename": "local-llm-studio-stats.csv", "mime": "text/csv", "content": out.getvalue()}


@router.delete("/api/stats")
def clear_stats(session: SessionDep) -> dict:
    """Forget timings and token counts. Replies, chats and everything else stay."""
    result = session.exec(
        update(Message)
        .where(Message.role == "assistant")
        .values(duration_ms=None, tokens_per_sec=None, prompt_tokens=None, completion_tokens=None)
    )  # type: ignore[call-overload]
    session.commit()
    return {"cleared": result.rowcount or 0}
