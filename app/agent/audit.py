"""The audit log: every proposed tool call is a row in tool_calls, whatever happens to it."""

import json
from datetime import datetime

from sqlalchemy import Engine
from sqlmodel import Session

from ..models import ToolCall, now

SUMMARY_CHARS = 2_000
ARGS_CHARS = 20_000


def create(engine: Engine, **fields) -> str:
    with Session(engine) as s:
        row = ToolCall(**fields)
        s.add(row)
        s.commit()
        return row.id


def update(engine: Engine, call_id: str, **fields) -> dict:
    with Session(engine) as s:
        row = s.get(ToolCall, call_id)
        if row is None:  # chat deleted meanwhile
            return {}
        for k, v in fields.items():
            setattr(row, k, v)
        s.add(row)
        s.commit()
        s.refresh(row)
        return to_dict(row)


def decided(engine: Engine, call_id: str, status: str, decision: str, **fields) -> dict:
    return update(engine, call_id, status=status, decision=decision, decided_at=now(), **fields)


def error_json(code: str, **params) -> str:
    return json.dumps({"code": code, "params": params}, ensure_ascii=False)


def _iso(d: datetime | None) -> str | None:
    return d.isoformat() if d else None


def to_dict(row: ToolCall, undo: str | None = None) -> dict:
    """`undo`: for a finished T2 call, "available" | "undone" | "unavailable" (snapshots)."""
    try:
        args = json.loads(row.args_json or "{}")
    except ValueError:
        args = {"_raw": row.args_json}
    return {
        "id": row.id,
        "chat_id": row.chat_id,
        "message_id": row.message_id,
        "tool": row.tool,
        "tier": row.tier,
        "args": args,
        "args_hash": row.args_hash,
        "preview": json.loads(row.preview_json) if row.preview_json else None,
        "status": row.status,
        "decision": row.decision,
        "decided_at": _iso(row.decided_at),
        "expires_at": _iso(row.expires_at),
        "result_summary": row.result_summary,
        "error": json.loads(row.error_json) if row.error_json else None,
        "duration_ms": row.duration_ms,
        "tainted": row.tainted,
        "source": row.source,
        "created_at": _iso(row.created_at),
        "undo": undo,
    }
