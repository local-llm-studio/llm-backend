"""Blind human rating routes (Phase 16 item 132). The pairing and the numbers are in services/blind.py."""

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import BlindSession, BlindVote, EvalResult, EvalRun, now
from ..services import blind as service
from .deps import SessionDep

router = APIRouter()


class StartBody(BaseModel):
    rater: str = Field(min_length=1, max_length=60)


class VoteBody(BaseModel):
    key: str = Field(min_length=1, max_length=200)
    choice: str = Field(pattern="^(a|b|tie)$")


def _run(session: Session, run_id: str) -> EvalRun:
    run = session.get(EvalRun, run_id)
    if run is None:
        raise AppError("EVAL_RUN_NOT_FOUND", 404, run_id=run_id)
    return run


def _session(session: Session, sid: str) -> BlindSession:
    s = session.get(BlindSession, sid)
    if s is None:
        raise AppError("EVAL_BLIND_NOT_FOUND", 404, session_id=sid)
    return s


def _results(session: Session, run_id: str) -> list[EvalResult]:
    return list(session.exec(select(EvalResult).where(EvalResult.run_id == run_id)))


def _votes(session: Session, sid: str) -> list[BlindVote]:
    return list(session.exec(select(BlindVote).where(BlindVote.session_id == sid).order_by(col(BlindVote.created_at))))


def _state(session: Session, s: BlindSession) -> dict:
    """What the rater sees: the next pair without model names; after finishing, this session's votes."""
    shown = service.pairs(_results(session, s.run_id), s.seed)
    voted = {v.pair_key: v for v in _votes(session, s.id)}
    finished = s.finished_at is not None
    nxt = None if finished else next((p for p in shown if p["key"] not in voted), None)
    out = {
        "id": s.id,
        "run_id": s.run_id,
        "rater": s.rater,
        "total": len(shown),
        "done": sum(1 for p in shown if p["key"] in voted),
        "finished": finished,
        "next": {"key": nxt["key"], "prompt": nxt["a"].prompt, "a": nxt["a"].output, "b": nxt["b"].output}
        if nxt
        else None,
    }
    if finished:  # revealed only now
        out["votes"] = [{"model_a": v.model_a, "model_b": v.model_b, "choice": v.choice} for v in voted.values()]
    return out


def _session_row(session: Session, s: BlindSession) -> dict:
    return {
        "id": s.id,
        "rater": s.rater,
        "created_at": s.created_at.isoformat(),
        "finished_at": s.finished_at.isoformat() if s.finished_at else None,
        "votes": len(_votes(session, s.id)),
    }


@router.get("/api/evals/runs/{run_id}/blind")
def overview(run_id: str, session: SessionDep) -> dict:
    _run(session, run_id)
    sessions = list(session.exec(select(BlindSession).where(BlindSession.run_id == run_id)))
    votes = [v for s in sessions for v in _votes(session, s.id)]
    return {
        "pairs": len(service.pairs(_results(session, run_id), 0)),
        "sessions": [_session_row(session, s) for s in sessions],
        "summary": service.summary(sessions, votes),
    }


@router.post("/api/evals/runs/{run_id}/blind")
def start(run_id: str, body: StartBody, session: SessionDep) -> dict:
    run = _run(session, run_id)
    if run.status != "done":
        raise AppError("EVAL_BLIND_NOT_READY", 409)
    if not service.pairs(_results(session, run_id), 0):
        raise AppError("EVAL_BLIND_NO_PAIRS", 409)  # needs two models that both answered
    import secrets

    s = BlindSession(run_id=run_id, rater=body.rater.strip(), seed=secrets.randbelow(2**31))
    session.add(s)
    session.commit()
    session.refresh(s)
    return _state(session, s)


@router.get("/api/evals/blind/{sid}")
def get_state(sid: str, session: SessionDep) -> dict:
    return _state(session, _session(session, sid))


@router.post("/api/evals/blind/{sid}/vote")
def vote(sid: str, body: VoteBody, session: SessionDep) -> dict:
    s = _session(session, sid)
    if s.finished_at is not None:
        raise AppError("EVAL_BLIND_FINISHED", 409)
    pair = next((p for p in service.pairs(_results(session, s.run_id), s.seed) if p["key"] == body.key), None)
    if pair is None:
        raise AppError("INVALID_PARAM", key="key")
    old = session.exec(select(BlindVote).where(BlindVote.session_id == sid, BlindVote.pair_key == body.key)).first()
    if old:
        session.delete(old)
    session.add(
        BlindVote(
            session_id=sid,
            pair_key=body.key,
            model_a=service.label(pair["a"]),
            model_b=service.label(pair["b"]),
            choice=body.choice,
        )
    )
    session.commit()
    return _state(session, s)


@router.post("/api/evals/blind/{sid}/finish")
def finish(sid: str, session: SessionDep) -> dict:
    s = _session(session, sid)
    if s.finished_at is None:
        s.finished_at = now()
        session.add(s)
        session.commit()
    return _state(session, s)


@router.delete("/api/evals/blind/{sid}")
def delete(sid: str, session: SessionDep) -> dict:
    session.delete(_session(session, sid))  # its votes go with it (ON DELETE CASCADE)
    session.commit()
    return {"deleted": sid}


@router.get("/api/evals/runs/{run_id}/blind/export")
def export(run_id: str, session: SessionDep) -> dict:
    _run(session, run_id)
    sessions = list(session.exec(select(BlindSession).where(BlindSession.run_id == run_id)))
    votes = [v for s in sessions for v in _votes(session, s.id)]
    prompts = {p["key"]: p["a"].prompt for p in service.pairs(_results(session, run_id), 0)}
    return {
        "filename": f"local-llm-studio-blind-{run_id[:8]}.csv",
        "mime": "text/csv",
        "content": service.export_csv(sessions, votes, prompts),
    }
