"""Agent mode: settings (with the kill switch), approvals, and the Activity log.

Approve and deny are async routes on purpose: they resolve a future the reply's stream is
waiting on, which must happen on the event loop, not in a worker thread.
"""

import json
import os
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlmodel import col, delete, select

from ..agent import admin, audit, bench, loop, paths, policy, snapshots
from ..agent import config as agent_config
from ..agent.approvals import APPROVAL_SECONDS
from ..agent.files import INSTALL_COMMAND, has_send2trash
from ..agent.tools import REGISTRY
from ..errors import AppError
from ..models import AgentBenchRun, Chat, ToolCall
from .deps import SessionDep

router = APIRouter()

STATUSES = {"pending", "approved", "denied", "expired", "running", "done", "failed", "cancelled"}
TIERS = {"T0", "T1", "T2", "T3"}


def _protected_items(request: Request, cfg: agent_config.AgentConfig) -> list[dict]:
    """kind: locked (never off), builtin (can be turned off), user (added in Settings)."""
    locked = {os.path.normcase(p) for p in paths.locked_folders(request.app.state.cfg.data_dir)}
    off = {os.path.normcase(p) for p in cfg.protected_off}
    items = [
        {
            "path": p,
            "kind": "locked" if os.path.normcase(p) in locked else "builtin",
            "on": os.path.normcase(p) not in off,
        }
        for p in request.app.state.agent_protected
    ]
    return items + [{"path": p, "kind": "user", "on": True} for p in cfg.protected_extra]


def _status(request: Request, cfg: agent_config.AgentConfig) -> dict:
    return {
        "elevated": admin.is_elevated(),
        "settings": agent_config.public(cfg),
        # what the tools refuse now, and every folder with whether the user may change it
        "protected": paths.effective_protected(request.app.state.agent_protected, cfg),
        "protected_items": _protected_items(request, cfg),
        "approval_seconds": APPROVAL_SECONDS,
        "tools": [{"name": t.name, "tier": t.tier, "enabled": t.enabled(cfg)} for t in REGISTRY.values()],
        # Size of the tool descriptions sent with every Agent message (what the model must read
        # first; with all tools this measured 5,945 characters, ~1,500 tokens).
        "tool_spec_chars": len(json.dumps([t.spec() for t in REGISTRY.values() if t.enabled(cfg)], ensure_ascii=False)),
        # The `agent` extra (send2trash) is needed for delete only.
        "extra": {"installed": has_send2trash(), "install_command": INSTALL_COMMAND},
        # Phase 14 item 116 (T-22): Playwright and its Chromium for the agent's browser
        "browser": request.app.state.chromium.as_dict(),
    }


@router.get("/api/agent")
def get_agent(request: Request, session: SessionDep) -> dict:
    return _status(request, agent_config.read(session))


@router.post("/api/agent/browser/install")
def install_browser(request: Request, session: SessionDep) -> dict:
    """Downloads Chromium with Playwright into DATA_DIR/agent/browser-bin (the user asked)."""
    request.app.state.chromium.start()
    return _status(request, agent_config.read(session))


@router.post("/api/agent/browser/cancel")
def cancel_browser(request: Request, session: SessionDep) -> dict:
    request.app.state.chromium.cancel()
    return _status(request, agent_config.read(session))


@router.put("/api/agent/settings")
def put_settings(changes: dict[str, Any], request: Request, session: SessionDep) -> dict:
    cfg_app = request.app.state.cfg
    cfg = agent_config.write(session, changes, request.app.state.agent_protected, cfg_app.data_dir, admin.is_elevated())
    if not cfg.enabled:
        loop.stop_all(request.app.state.approvals)  # the kill switch
    return _status(request, cfg)


class ClientResult(BaseModel):
    """What the open app's Python sandbox gave back for a run_python call (T-17)."""

    nonce: str = Field(min_length=10, max_length=100)
    stdout: str = Field(default="", max_length=200_000)
    stderr: str = Field(default="", max_length=50_000)
    error: str = Field(default="", max_length=50_000)
    images: list[str] = Field(default_factory=list, max_length=5)


@router.post("/api/agent/calls/{call_id}/client-result")
async def client_result(call_id: str, body: ClientResult, request: Request) -> dict:
    if not request.app.state.client_exec.resolve(call_id, body.nonce, body.model_dump(exclude={"nonce"})):
        raise AppError("APPROVAL_NOT_FOUND", 404, call_id=call_id)
    return {"ok": True}


@router.post("/api/agent/connectors/notion/test")
async def test_notion(session: SessionDep) -> dict:
    """Who the saved Notion token belongs to (Settings › Connectors). Sends only the token."""
    from ..agent import notion

    cfg = agent_config.read(session)
    if not cfg.notion_token:
        raise AppError("NOTION_FAILED", 409, reason="notion_token")
    return await notion.test_connection(cfg.notion_token)


class ApproveBody(BaseModel):
    args_hash: str = Field(min_length=64, max_length=64)
    remember: bool = False  # "allow for this chat" (only where the policy offers it)


def _check_still_allowed(session, call_id: str) -> ToolCall:
    row = session.get(ToolCall, call_id)
    if row is None or row.status != "pending":
        raise AppError("APPROVAL_NOT_FOUND", 404, call_id=call_id)
    chat = session.get(Chat, row.chat_id)
    # T-20b: a project folder's chat asks for its file changes with Agent mode off too
    mode = bool(chat and chat.agent_mode) or loop.folder_live(session, chat)
    blocked = policy.gate(agent_config.read(session), mode, admin.is_elevated())
    if blocked:
        raise AppError(blocked, 403)
    return row


@router.post("/api/agent/calls/{call_id}/approve")
async def approve(call_id: str, body: ApproveBody, request: Request, session: SessionDep) -> dict:
    _check_still_allowed(session, call_id)
    request.app.state.approvals.approve(call_id, body.args_hash, body.remember)
    return {"approved": call_id}


@router.post("/api/agent/calls/{call_id}/deny")
async def deny(call_id: str, request: Request) -> dict:
    # Denying is always possible, even with the agent switched off.
    request.app.state.approvals.deny(call_id)
    return {"denied": call_id}


def _filtered(chat_id, tool, status, tier, date_from, date_to):
    query = select(ToolCall)
    if chat_id:
        query = query.where(ToolCall.chat_id == chat_id)
    if tool:
        query = query.where(ToolCall.tool == tool)
    if status:
        if status not in STATUSES:
            raise AppError("INVALID_PARAM", key="status")
        query = query.where(ToolCall.status == status)
    if tier:
        if tier not in TIERS:
            raise AppError("INVALID_PARAM", key="tier")
        query = query.where(ToolCall.tier == tier)
    if date_from:
        query = query.where(ToolCall.created_at >= date_from)
    if date_to:
        query = query.where(ToolCall.created_at <= date_to)
    return query


@router.get("/api/agent/calls")
def list_calls(
    session: SessionDep,
    chat_id: str | None = None,
    tool: str | None = None,
    status: str | None = None,
    tier: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict:
    query = _filtered(chat_id, tool, status, tier, date_from, date_to)
    total = session.exec(select(func.count()).select_from(query.subquery())).one()
    rows = list(
        session.exec(
            query.order_by(col(ToolCall.created_at).desc()).offset(max(offset, 0)).limit(min(max(limit, 1), 500))
        )
    )
    titles = {c.id: c.title for c in session.exec(select(Chat))}
    undo = snapshots.status_map(session, [r.id for r in rows])
    items = [{**audit.to_dict(r, undo.get(r.id)), "chat_title": titles.get(r.chat_id, "")} for r in rows]
    return {"items": items, "total": total}


class BenchBody(BaseModel):
    provider: str = Field(pattern="^(ollama|lmstudio)$")
    model: str = Field(min_length=1, max_length=300)


@router.post("/api/agent/bench")
# async: the background task needs the event loop (a plain def runs in a worker thread)
async def start_bench(body: BenchBody, request: Request) -> dict:
    """Run one model through the readiness test (Phase 10 item 70); one run at a time."""
    return {"id": request.app.state.bench.start(body.provider, body.model)}


@router.get("/api/agent/bench")
def list_bench(request: Request, session: SessionDep) -> dict:
    rows = session.exec(select(AgentBenchRun).order_by(col(AgentBenchRun.started_at).desc()).limit(50))
    return {
        "runs": [bench.run_dict(r) for r in rows],
        "progress": request.app.state.bench.progress,
        "ready_ratio": agent_config.read(session).ready_percent / 100,
        "tasks": [t.id for t in bench.bench_tasks.TASKS],
    }


@router.post("/api/agent/bench/cancel")
def cancel_bench(request: Request) -> dict:
    request.app.state.bench.cancel()
    return {"cancelling": request.app.state.bench.busy()}


@router.delete("/api/agent/bench/{run_id}")
def delete_bench(run_id: str, session: SessionDep) -> dict:
    """Remove a readiness test from the list (a running one is cancelled first, not deleted)."""
    run = session.get(AgentBenchRun, run_id)
    if run is None:
        raise AppError("BENCH_NOT_FOUND", 404, run_id=run_id)
    if run.status == "running":
        raise AppError("BENCH_RUNNING", 409)
    session.delete(run)
    session.commit()
    return {"deleted": run_id}


@router.post("/api/agent/calls/{call_id}/undo")
def undo_call(call_id: str, request: Request, session: SessionDep) -> dict:
    """Put back what a finished T2 call changed (a user action; no tool can do this). Refused when
    the result changed since, or a path is no longer inside an allowed folder."""
    cfg = agent_config.read(session)
    folder = request.app.state.cfg.data_dir / "agent" / "snapshots"
    protected = paths.effective_protected(request.app.state.agent_protected, cfg)
    result = snapshots.undo(session, folder, call_id, cfg.roots, protected)
    row = session.get(ToolCall, call_id)
    return {**result, "call": audit.to_dict(row, "undone") if row else None}


@router.get("/api/agent/calls/export")
def export_calls(
    session: SessionDep,
    chat_id: str | None = None,
    tool: str | None = None,
    status: str | None = None,
    tier: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
) -> dict:
    query = _filtered(chat_id, tool, status, tier, date_from, date_to)
    rows = session.exec(query.order_by(col(ToolCall.created_at)))
    text = "".join(json.dumps(audit.to_dict(r), ensure_ascii=False) + "\n" for r in rows)
    return {"filename": "local-llm-studio-agent-activity.jsonl", "mime": "application/jsonl", "content": text}


@router.delete("/api/agent/calls")
def clear_calls(session: SessionDep) -> dict:
    """Clear the log. Calls still waiting or running stay (their turn is not over)."""
    result = session.exec(delete(ToolCall).where(col(ToolCall.status).not_in(["pending", "running"])))  # type: ignore[call-overload]
    session.commit()
    return {"deleted": result.rowcount or 0}
