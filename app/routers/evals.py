"""Evaluation suite routes. The runner is in services/evals.py."""

import csv
import hashlib
import io
import json
import re
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlmodel import Session, col, delete, select

from ..errors import AppError
from ..models import EvalItem, EvalResult, EvalRun, EvalSet, SettingRow
from ..providers import PROVIDERS
from ..services import evals as service
from .deps import SessionDep

router = APIRouter()

SEEDED_KEY = "evals.seeded"
RATINGS = ("good", "ok", "bad")


class ItemBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)
    reference: str = Field(default="", max_length=20_000)
    checks: list[dict] = Field(default_factory=list, max_length=10)
    language: str = Field(default="", max_length=10)
    tags: list[str] = Field(default_factory=list, max_length=10)


class SetBody(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    items: list[ItemBody] = Field(default_factory=list, max_length=500)


def _item_dict(i: EvalItem) -> dict:
    return {
        "id": i.id,
        "prompt": i.prompt,
        "reference": i.reference,
        "checks": json.loads(i.checks_json),
        "language": i.language,
        "tags": json.loads(i.tags),
    }


def set_hash(session: Session, set_id: str) -> str:
    """SHA-256 of a set's questions, references, checks, languages and tags, in order: two runs
    with the same hash were measured on exactly the same set."""
    rows = session.exec(select(EvalItem).where(EvalItem.set_id == set_id).order_by(col(EvalItem.ordinal)))
    canon = [[i.prompt, i.reference, json.loads(i.checks_json), i.language, json.loads(i.tags)] for i in rows]
    return hashlib.sha256(json.dumps(canon, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _set_dict(session: Session, s: EvalSet, items: bool = True) -> dict:
    rows = list(session.exec(select(EvalItem).where(EvalItem.set_id == s.id).order_by(col(EvalItem.ordinal))))
    d = {"id": s.id, "name": s.name, "created_at": s.created_at.isoformat(), "item_count": len(rows),
         "locked": s.locked, "version": s.version, "parent_id": s.parent_id}  # fmt: skip
    if items:
        d["items"] = [_item_dict(i) for i in rows]
    return d


def _get_set(session: Session, set_id: str) -> EvalSet:
    s = session.get(EvalSet, set_id)
    if s is None:
        raise AppError("EVAL_SET_NOT_FOUND", 404, set_id=set_id)
    return s


def _write_items(session: Session, set_id: str, items: list[ItemBody]) -> None:
    session.exec(delete(EvalItem).where(EvalItem.set_id == set_id))  # type: ignore[call-overload]
    for n, it in enumerate(items):
        session.add(
            EvalItem(
                set_id=set_id,
                ordinal=n,
                prompt=it.prompt,
                reference=it.reference,
                checks_json=json.dumps(service.validate_checks(it.checks), ensure_ascii=False),
                language=it.language,
                tags=json.dumps(sorted({t.strip()[:40] for t in it.tags if t.strip()}), ensure_ascii=False),
            )
        )


def _seed(session: Session) -> None:
    if session.get(SettingRow, SEEDED_KEY):
        return
    s = EvalSet(name=service.STARTER["name"])
    session.add(s)
    session.flush()
    _write_items(session, s.id, [ItemBody(**i) for i in service.STARTER["items"]])
    session.merge(SettingRow(key=SEEDED_KEY, value_json="true"))
    session.commit()


@router.get("/api/evals/sets")
def list_sets(session: SessionDep) -> list[dict]:
    _seed(session)
    return [_set_dict(session, s, items=False) for s in session.exec(select(EvalSet).order_by(col(EvalSet.created_at)))]


@router.post("/api/evals/sets")
def create_set(body: SetBody, session: SessionDep) -> dict:
    s = EvalSet(name=body.name.strip())
    session.add(s)
    session.flush()
    _write_items(session, s.id, body.items)
    session.commit()
    return _set_dict(session, s)


@router.get("/api/evals/sets/{set_id}")
def get_set(set_id: str, session: SessionDep) -> dict:
    return _set_dict(session, _get_set(session, set_id))


@router.put("/api/evals/sets/{set_id}")
def update_set(set_id: str, body: SetBody, session: SessionDep) -> dict:
    s = _get_set(session, set_id)
    if s.locked:
        raise AppError("EVAL_SET_LOCKED", 409, set_id=set_id)  # make a new version instead
    s.name = body.name.strip()
    session.add(s)
    _write_items(session, s.id, body.items)
    session.commit()
    return _set_dict(session, s)


@router.post("/api/evals/sets/{set_id}/lock")
def lock_set(set_id: str, session: SessionDep) -> dict:
    """Freeze the set so results stay comparable. One way: a change is a new version."""
    s = _get_set(session, set_id)
    s.locked = True
    session.add(s)
    session.commit()
    return _set_dict(session, s)


@router.post("/api/evals/sets/{set_id}/new-version")
def new_version(set_id: str, session: SessionDep) -> dict:
    """A copy of the set to edit (version + 1, not locked); the old version stays as it was."""
    old = _get_set(session, set_id)
    base = re.sub(r"\s+v\d+$", "", old.name)
    copy = EvalSet(name=f"{base} v{old.version + 1}", version=old.version + 1, parent_id=old.id)
    session.add(copy)
    session.flush()
    rows = session.exec(select(EvalItem).where(EvalItem.set_id == old.id).order_by(col(EvalItem.ordinal)))
    for i in rows:
        session.add(EvalItem(set_id=copy.id, ordinal=i.ordinal, prompt=i.prompt, reference=i.reference,
                             checks_json=i.checks_json, language=i.language, tags=i.tags))  # fmt: skip
    session.commit()
    return _set_dict(session, copy)


@router.delete("/api/evals/sets/{set_id}")
def delete_set(set_id: str, request: Request, session: SessionDep) -> dict:
    s = _get_set(session, set_id)
    for run in session.exec(select(EvalRun).where(EvalRun.set_id == set_id, EvalRun.status == "running")):
        request.app.state.evals.cancel(run.id)
    session.delete(s)
    session.commit()
    return {"deleted": set_id}


class Target(BaseModel):
    provider: str
    model: str = Field(min_length=1, max_length=300)


class RunBody(BaseModel):
    set_id: str
    targets: list[Target] = Field(min_length=1, max_length=8)
    judge: Target | None = None
    # Lao prompts through the pivot translation (to compare with a direct run).
    pivot_lang: Literal["", "en", "th"] = ""


def _run_dict(run: EvalRun, progress: dict | None) -> dict:
    return {
        "id": run.id,
        "set_id": run.set_id,
        "models": json.loads(run.models_json),
        "judge": json.loads(run.judge_json) if run.judge_json else None,
        "pivot_lang": run.pivot_lang,
        "set_hash": run.set_hash,
        "status": run.status,
        "error": json.loads(run.error_json) if run.error_json else None,
        "started_at": run.started_at.isoformat(),
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "progress": progress,
    }


@router.post("/api/evals/runs")
async def start_run(body: RunBody, request: Request, session: SessionDep) -> dict:
    _get_set(session, body.set_id)
    for t in [*body.targets, *([body.judge] if body.judge else [])]:
        if t.provider not in PROVIDERS and t.provider != "llamacpp":  # llamacpp: a My AI file in the app
            raise AppError("UNKNOWN_PROVIDER", provider=t.provider)
    if not session.exec(select(EvalItem.id).where(EvalItem.set_id == body.set_id)).first():
        raise AppError("EVAL_SET_EMPTY")
    if body.pivot_lang:
        status = request.app.state.translator.status()
        if not status["installed"]:
            raise AppError(
                "TRANSLATE_EXTRA_MISSING", 501, module=status["missing_module"], command=status["install_command"]
            )
        if not status["downloaded"]:
            raise AppError("TRANSLATE_MODEL_MISSING", 409)
    run = EvalRun(
        set_id=body.set_id,
        set_hash=set_hash(session, body.set_id),
        models_json=json.dumps([t.model_dump() for t in body.targets]),
        judge_json=json.dumps(body.judge.model_dump()) if body.judge else None,
        pivot_lang=body.pivot_lang,
    )
    session.add(run)
    session.commit()
    session.refresh(run)
    request.app.state.evals.start(run.id)
    return _run_dict(run, request.app.state.evals.progress.get(run.id))


@router.get("/api/evals/runs")
def list_runs(request: Request, session: SessionDep, set_id: str | None = None) -> list[dict]:
    q = select(EvalRun)
    if set_id:
        q = q.where(EvalRun.set_id == set_id)
    runs = session.exec(q.order_by(col(EvalRun.started_at).desc()))
    return [_run_dict(r, request.app.state.evals.progress.get(r.id)) for r in runs]


def _result_dict(r: EvalResult) -> dict:
    return {
        "id": r.id,
        "item_id": r.item_id,
        "model": r.model,
        "provider": r.provider,
        "prompt": r.prompt,
        "output": r.output,
        "error_code": r.error_code,
        "latency_ms": r.latency_ms,
        "tokens_per_sec": r.tokens_per_sec,
        "auto_score": r.auto_score,
        "checks": json.loads(r.checks_json) if r.checks_json else [],
        "manual_rating": r.manual_rating,
        "judge_score": r.judge_score,
        "notes": r.notes,
    }


@router.get("/api/evals/runs/{run_id}")
def get_run(run_id: str, request: Request, session: SessionDep) -> dict:
    run = session.get(EvalRun, run_id)
    if run is None:
        raise AppError("EVAL_RUN_NOT_FOUND", 404, run_id=run_id)
    results = session.exec(select(EvalResult).where(EvalResult.run_id == run_id))
    return {
        **_run_dict(run, request.app.state.evals.progress.get(run_id)),
        "results": [_result_dict(r) for r in results],
    }


@router.post("/api/evals/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request) -> dict:
    return {"cancelled": request.app.state.evals.cancel(run_id)}


@router.delete("/api/evals/runs/{run_id}")
def delete_run(run_id: str, request: Request, session: SessionDep) -> dict:
    run = session.get(EvalRun, run_id)
    if run is None:
        raise AppError("EVAL_RUN_NOT_FOUND", 404, run_id=run_id)
    request.app.state.evals.cancel(run_id)
    session.delete(run)
    session.commit()
    return {"deleted": run_id}


class RatingBody(BaseModel):
    manual_rating: str | None = None
    notes: str = Field(default="", max_length=2000)


@router.put("/api/evals/results/{result_id}")
def rate_result(result_id: str, body: RatingBody, session: SessionDep) -> dict:
    r = session.get(EvalResult, result_id)
    if r is None:
        raise AppError("EVAL_RESULT_NOT_FOUND", 404, result_id=result_id)
    if body.manual_rating is not None and body.manual_rating not in RATINGS:
        raise AppError("INVALID_PARAM", key="manual_rating")
    r.manual_rating, r.notes = body.manual_rating, body.notes
    session.add(r)
    session.commit()
    return _result_dict(r)


@router.get("/api/evals/runs/{run_id}/export")
def export_run(run_id: str, session: SessionDep) -> dict:
    results = session.exec(select(EvalResult).where(EvalResult.run_id == run_id))
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["provider", "model", "prompt", "output", "error", "latency_ms", "tokens_per_sec",
                "manual_rating", "auto_score", "judge_score_unreliable", "notes"])  # fmt: skip
    for r in results:
        w.writerow([r.provider, r.model, r.prompt, r.output, r.error_code or "", r.latency_ms, r.tokens_per_sec,
                    r.manual_rating or "", r.auto_score, r.judge_score, r.notes])  # fmt: skip
    return {"filename": f"local-llm-studio-eval-{run_id[:8]}.csv", "mime": "text/csv", "content": out.getvalue()}


@router.get("/api/evals/sets/{set_id}/summary")
def summary(set_id: str, session: SessionDep) -> list[dict]:
    """Per run and model: manual ratings, average automatic score and speed (runs over time)."""
    rating = func.sum
    rows = session.exec(
        select(
            EvalRun.id,
            EvalRun.started_at,
            EvalResult.provider,
            EvalResult.model,
            func.count(),
            rating(func.iif(EvalResult.manual_rating == "good", 1, 0)),
            rating(func.iif(EvalResult.manual_rating == "ok", 1, 0)),
            rating(func.iif(EvalResult.manual_rating == "bad", 1, 0)),
            func.avg(EvalResult.auto_score),
            func.avg(EvalResult.judge_score),
            func.avg(EvalResult.latency_ms),
            func.avg(EvalResult.tokens_per_sec),
        )
        .join(EvalResult, EvalResult.run_id == EvalRun.id)  # type: ignore[arg-type]
        .where(EvalRun.set_id == set_id)
        .group_by(EvalRun.id, EvalResult.provider, EvalResult.model)
        .order_by(col(EvalRun.started_at))
    ).all()
    keys = ("run_id", "started_at", "provider", "model", "answers", "good", "ok", "bad", "avg_auto",
            "avg_judge", "avg_latency_ms", "avg_tokens_per_sec")  # fmt: skip
    out = []
    for row in rows:
        d = dict(zip(keys, row, strict=True))
        d["started_at"] = d["started_at"].isoformat()
        for k in ("avg_auto", "avg_judge", "avg_latency_ms", "avg_tokens_per_sec"):
            d[k] = round(d[k], 2) if d[k] is not None else None
        out.append(d)
    return out
