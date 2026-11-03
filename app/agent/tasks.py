"""Tasks: long multi-step work in one folder, run in the background.

A task is a goal + one folder (inside an allowed root) + a model. Each turn runs through the
same agent loop as chat (agent_reply), with:
- config_override: the task folder is the only root; max_task_steps calls; the user's other
  settings (policy, switches, master switch) unchanged;
- the app's shared Approvals: approvals go through the same backend-checked routes; pending ones
  are kept here so the Tasks page can show them (there is no open chat stream);
- snapshots for undo; update_plan (task_only) keeps the plan on the task row.
A turn ends done, failed, stopped, or paused (an approval expired, the step limit was reached, or
the app restarted); a paused or stopped task can continue (resume).
"""

import asyncio
import json
import logging
from dataclasses import replace
from datetime import UTC
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, text
from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import AgentBenchRun, AgentSnapshot, AgentTask, Chat, ChatFolder, Message, ToolCall, now
from ..providers import get_provider
from ..providers.base import ChatParams
from ..services.streaming import request_stop
from . import config as agent_config
from . import paths, policy, snapshots
from .approvals import Approvals
from .bench import _event
from .loop import AgentRun, agent_reply, with_instruction, wrap_untrusted
from .tools import available

log = logging.getLogger(__name__)

GOAL_CHARS = 4_000
LOG_LINES = 60  # earlier steps given back to the model when a task continues

TASK_INSTRUCTION = (
    "You are working on a task in the folder {folder}, using the tools. Work step by step. "
    "First make a short plan with update_plan, then keep it current (todo, doing, done). "
    "Read a file before you edit it, and prefer edit_file for small changes. When the task is "
    "finished, answer with a short report of what you did."
)


def task_dict(t: AgentTask, pending: list[dict] | None = None) -> dict[str, Any]:
    def iso(d):
        return d.replace(tzinfo=UTC).isoformat() if d and d.tzinfo is None else (d.isoformat() if d else None)

    return {
        "id": t.id,
        "chat_id": t.chat_id,
        "goal": t.goal,
        "folder": t.folder,
        "provider": t.provider,
        "model": t.model,
        "status": t.status,
        "plan": json.loads(t.plan_json or "[]"),
        "steps": t.steps,
        "max_steps": t.max_steps,
        "max_minutes": t.max_minutes,
        "allow_edits": t.allow_edits,
        "project_id": t.project_id,
        "report": t.report,
        "error": json.loads(t.error_json) if t.error_json else None,
        "created_at": iso(t.created_at),
        "started_at": iso(t.started_at),
        "finished_at": iso(t.finished_at),
        "pending": pending or [],
    }


def mark_interrupted(engine: Engine) -> None:
    """At startup: a task that was running is paused (it can continue)."""
    with engine.begin() as conn:
        conn.execute(text("UPDATE agent_tasks SET status='paused' WHERE status='running'"))


def readiness(session: Session, provider: str, model: str) -> dict[str, Any] | None:
    """The model's latest finished readiness test, or None."""
    row = session.exec(
        select(AgentBenchRun)
        .where(AgentBenchRun.provider == provider, AgentBenchRun.model == model, AgentBenchRun.status == "finished")
        .order_by(col(AgentBenchRun.started_at).desc())
    ).first()
    return {"passed": row.passed, "total": row.total} if row else None


class TaskRunner:
    def __init__(self, engine_fn, data_dir: Path, protected: list[str], approvals: Approvals):
        self._engine = engine_fn
        self._snapshots = data_dir / "agent" / "snapshots"
        self._data_dir = data_dir
        self._protected = protected
        self._approvals = approvals
        self._job: asyncio.Task | None = None
        self.task_id: str | None = None  # the task running now
        self._reply: str | None = None
        self._stopping = False
        self.pending: dict[str, dict] = {}  # call id -> the tool_pending payload

    def busy(self) -> bool:
        return self._job is not None and not self._job.done()

    # --- start, resume, stop -----------------------------------------------------------------

    def project_root(self, s: Session, project: ChatFolder | None, cfg) -> str:
        """The real path of a project's folder, checked like an allowed folder (T-20c)."""
        if project is None or not project.root_path:
            raise AppError("PROJECT_NO_FOLDER", 409)
        protected = paths.effective_protected(self._protected, cfg)
        return paths.check_root(project.root_path, protected, self._data_dir)

    def create(
        self,
        goal: str,
        folder: str,
        provider: str,
        model: str,
        allow_edits: bool,
        force: bool = False,
        project_id: str | None = None,
    ) -> str:
        """A new task. With `project_id` its only allowed folder is that project's folder (or a
        folder inside it; `folder` may be relative to it): Agent settings' folders are not used."""
        goal = goal.strip()
        if not goal or len(goal) > GOAL_CHARS:
            raise AppError("INVALID_TASK", field="goal")
        if self.busy():
            raise AppError("TASK_BUSY", 409)
        with Session(self._engine()) as s:
            cfg = agent_config.read(s)
            blocked = policy.gate(cfg, True, _elevated())
            if blocked:
                raise AppError(blocked, 403)
            protected = paths.effective_protected(self._protected, cfg)
            if project_id is not None:
                root = self.project_root(s, s.get(ChatFolder, project_id), cfg)
                real = paths.resolve_in_roots(folder.strip() or root, [root], protected)  # inside the project's folder
            else:
                real = paths.resolve_in_roots(folder, cfg.roots, protected)  # inside an allowed root
            if not Path(real).is_dir():
                raise AppError("NOT_A_FOLDER", path=real)
            score = readiness(s, provider, model)
            need = cfg.ready_percent
            if not force and (score is None or score["passed"] * 100 < need * score["total"]):
                raise AppError(
                    "AGENT_MODEL_NOT_READY",
                    409,
                    model=model,
                    passed=score["passed"] if score else 0,
                    total=score["total"] if score else 0,
                    need=need,
                )
            grants = policy.Grants(set(), [real] if allow_edits else [])
            chat = Chat(
                kind="compare",
                title=f"Task: {goal[:60]}",
                provider=provider,
                model=model,
                agent_mode=True,
                agent_grants_json=grants.to_json(),
            )
            s.add(chat)
            s.flush()
            task = AgentTask(
                chat_id=chat.id,
                goal=goal,
                folder=real,
                provider=provider,
                model=model,
                max_steps=cfg.max_task_steps,
                max_minutes=cfg.max_task_minutes,
                allow_edits=allow_edits,
                project_id=project_id,
            )
            s.add(task)
            s.commit()
            task_id = task.id
        self._begin(task_id, resume=False)
        return task_id

    def resume(self, task_id: str) -> None:
        if self.busy():
            raise AppError("TASK_BUSY", 409)
        with Session(self._engine()) as s:
            task = s.get(AgentTask, task_id)
            if task is None:
                raise AppError("TASK_NOT_FOUND", 404, task_id=task_id)
            if task.status not in ("paused", "stopped", "failed"):
                raise AppError("TASK_NOT_PAUSED", 409, task_status=task.status)
            cfg = agent_config.read(s)
            blocked = policy.gate(cfg, True, _elevated())
            if blocked:
                raise AppError(blocked, 403)
            if task.project_id is not None:
                # the project's folder is checked again, and the task's folder must still be in it
                root = self.project_root(s, s.get(ChatFolder, task.project_id), cfg)
                paths.resolve_in_roots(task.folder, [root], paths.effective_protected(self._protected, cfg))
        self._begin(task_id, resume=True)

    def stop(self, task_id: str) -> None:
        if self.task_id != task_id or not self.busy():
            raise AppError("TASK_NOT_RUNNING", 409)
        self._stopping = True
        if self._reply:
            self._approvals.cancel(message_id=self._reply)
            request_stop(self._reply)

    def shutdown(self) -> None:
        if self.busy():
            self._stopping = True
            if self._reply:
                request_stop(self._reply)
            self._job.cancel()  # type: ignore[union-attr]

    async def wait(self) -> None:
        if self._job:
            await asyncio.gather(self._job, return_exceptions=True)

    def _begin(self, task_id: str, resume: bool) -> None:
        self._stopping = False
        self.pending = {}
        self.task_id = task_id
        self._job = asyncio.create_task(self._turn(task_id, resume))

    # --- one turn ---------------------------------------------------------------------------

    def _history(self, s: Session, task: AgentTask, resume: bool) -> tuple[list[dict], str, bool]:
        """(messages for the model, the user message text, tainted)."""
        goal = f"{TASK_INSTRUCTION.format(folder=task.folder)}\n\nTask: {task.goal}"
        if not resume:
            return [{"role": "user", "content": goal}], goal, False
        calls = list(
            s.exec(select(ToolCall).where(ToolCall.chat_id == task.chat_id).order_by(col(ToolCall.created_at)))
        )[-LOG_LINES:]
        log_lines = [f"- {c.tool} {c.args_json[:200]} -> {c.status}: {(c.result_summary or '')[:300]}" for c in calls]
        plan = json.loads(task.plan_json or "[]")
        note = (
            "Continue the task where you stopped. Do not repeat steps that are done.\n"
            f"Your plan: {json.dumps(plan, ensure_ascii=False)}\n"
            + (wrap_untrusted("earlier_steps", "\n".join(log_lines)) if log_lines else "No steps were taken yet.")
        )
        history = [{"role": "user", "content": goal}]
        if task.report:
            history.append({"role": "assistant", "content": task.report})
        history.append({"role": "user", "content": note})
        return history, note, bool(log_lines)

    async def _turn(self, task_id: str, resume: bool) -> None:
        engine = self._engine()
        status, error, report = "done", None, ""
        try:
            with Session(engine) as s:
                task = s.get(AgentTask, task_id)
                assert task is not None
                cfg = agent_config.read(s)
                history, question, tainted = self._history(s, task, resume)
                chat = s.get(Chat, task.chat_id)
                parent = chat.active_leaf_id if chat else None
                user = Message(chat_id=task.chat_id, parent_id=parent, role="user", content=question)
                s.add(user)
                s.flush()
                reply = Message(chat_id=task.chat_id, parent_id=user.id, role="assistant", status="streaming")
                s.add(reply)
                s.flush()
                if chat:
                    chat.active_leaf_id = reply.id
                    s.add(chat)
                task.status, task.started_at, task.error_json = "running", task.started_at or now(), None
                s.add(task)
                s.commit()
                reply_id, folder, chat_id = reply.id, task.folder, task.chat_id
                steps_left = max(1, task.max_steps - task.steps)
                minutes, allow_edits = task.max_minutes, task.allow_edits
                provider = get_provider(task.provider, s)
                model = task.model
            override = replace(cfg, roots=[folder], max_steps=steps_left)
            if allow_edits:
                override = replace(override, policy={**cfg.policy, "T2": "chat_folder"})
            run = AgentRun(
                engine=engine,
                provider=provider,
                model=model,
                params=ChatParams(),
                chat_id=chat_id,
                reply_id=reply_id,
                tools=available(cfg, task=True),
                approvals=self._approvals,
                protected=self._protected,
                tainted=tainted,
                approval_seconds=float(minutes * 60),
                snapshot_dir=self._snapshots,
                config_override=override,
                compact=True,
            )
            self._reply = reply_id
            end_code = None

            async def consume() -> None:
                nonlocal report, end_code
                async for chunk in agent_reply(run, with_instruction(history, override), {}):
                    event, data = _event(chunk)
                    if event == "tool_pending":
                        self.pending[data["id"]] = data
                    elif event in ("tool_running", "tool_result"):
                        self.pending.pop(data.get("id", ""), None)
                    elif event in ("done", "error"):
                        report = (data.get("message") or {}).get("content") or ""
                        if event == "error":
                            end_code = data.get("code")

            try:
                await asyncio.wait_for(consume(), minutes * 60)
            except TimeoutError:
                request_stop(reply_id)
                end_code = "TASK_TIME_LIMIT"
            with Session(engine) as s:
                expired = s.exec(
                    select(ToolCall).where(ToolCall.message_id == reply_id, ToolCall.status == "expired")
                ).first()
                task = s.get(AgentTask, task_id)
                if task is not None:
                    task.steps += run.steps
                    s.add(task)
                    s.commit()
            if self._stopping:
                status = "stopped"
            elif expired is not None or end_code in ("AGENT_STEP_LIMIT", "TASK_TIME_LIMIT"):
                status = "paused"
                error = {"code": end_code or "APPROVAL_EXPIRED", "params": {}}
            elif end_code:
                status, error = "failed", {"code": end_code, "params": {}}
        except asyncio.CancelledError:
            status = "paused"
            raise
        except AppError as e:
            status, error = "failed", e.body()["error"]
        except Exception as e:  # noqa: BLE001 - shown on the task, logged in full
            log.exception("Task %s failed", task_id)
            status, error = "failed", {"code": "TASK_FAILED", "params": {"detail": str(e)[:300]}}
        finally:
            self._reply = None
            self.pending = {}
            with Session(engine) as s:
                task = s.get(AgentTask, task_id)
                if task is not None:
                    task.status = status
                    task.error_json = json.dumps(error) if error else None
                    if report:
                        task.report = report
                    task.finished_at = now()
                    s.add(task)
                    s.commit()

    # --- undo all -----------------------------------------------------------------------------

    def undo_all(self, session: Session, task_id: str) -> dict[str, Any]:
        """Undo the task's file changes, newest first; stops at the first one that cannot be."""
        task = session.get(AgentTask, task_id)
        if task is None:
            raise AppError("TASK_NOT_FOUND", 404, task_id=task_id)
        if self.task_id == task_id and self.busy():
            raise AppError("TASK_BUSY", 409)
        cfg = agent_config.read(session)
        rows = session.exec(
            select(AgentSnapshot)
            .where(AgentSnapshot.chat_id == task.chat_id, col(AgentSnapshot.undone_at).is_(None))
            .order_by(col(AgentSnapshot.created_at).desc())
        ).all()
        undone = 0
        for r in list(rows):
            try:
                snapshots.undo(
                    session, self._snapshots, r.call_id, cfg.roots, paths.effective_protected(self._protected, cfg)
                )
            except AppError as e:
                left = len(rows) - undone
                return {"undone": undone, "left": left, "stopped_at": r.call_id, "error": e.body()["error"]}
            undone += 1
        return {"undone": undone, "left": 0, "stopped_at": None, "error": None}


def _elevated() -> bool:
    from . import admin

    return admin.is_elevated()
