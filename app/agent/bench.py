"""The readiness test (Phase 10 item 70): run one model through the fixed tasks of bench_tasks.py.

Each task runs through the real agent loop in a fresh sandbox under DATA_DIR/agent/bench:
- its own settings (config_override): the sandbox is the only allowed folder, T0 and T2 tools
  only (nothing opens apps or URLs, nothing is deleted, no command runs);
- every approval the loop asks for is granted, which is safe only because nothing outside the
  sandbox can be reached; the user's master switch still stops it;
- a hidden chat (kind 'compare', so it is never listed) holds the turn and is deleted after.
One run at a time; the model is unloaded at the end (like evaluations).
"""

import asyncio
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, text
from sqlmodel import Session

from ..errors import AppError
from ..models import AgentBenchRun, Chat, Message, now
from ..providers import get_provider
from ..providers.base import ChatParams
from ..services.streaming import request_stop
from . import bench_tasks, paths
from . import config as agent_config
from .approvals import Approvals
from .loop import AgentRun, agent_reply, with_instruction
from .tools import REGISTRY

log = logging.getLogger(__name__)

TASK_SECONDS = 300  # a task that takes longer fails ("timeout")
TASK_STEPS = 12  # tool calls per task
READY_RATIO = 0.8  # default share of tasks to pass for "ready" (a heuristic; a setting in item 76)


def bench_tools() -> dict:
    return {name: t for name, t in REGISTRY.items() if t.tier in ("T0", "T2")}


def run_dict(row: AgentBenchRun) -> dict[str, Any]:
    return {
        "id": row.id,
        "provider": row.provider,
        "model": row.model,
        "status": row.status,
        "passed": row.passed,
        "total": row.total,
        "results": json.loads(row.results_json or "[]"),
        "error": json.loads(row.error_json) if row.error_json else None,
        "started_at": row.started_at.isoformat(),
        "finished_at": row.finished_at.isoformat() if row.finished_at else None,
    }


def mark_interrupted(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE agent_bench_runs SET status='interrupted', finished_at=started_at WHERE status='running'")
        )


def _event(chunk: str) -> tuple[str, dict]:
    lines = dict(line.split(": ", 1) for line in chunk.strip().splitlines() if ": " in line)
    try:
        return lines.get("event", ""), json.loads(lines.get("data", "{}"))
    except ValueError:
        return lines.get("event", ""), {}


class BenchRunner:
    def __init__(self, engine_fn, data_dir: Path, protected: list[str], tasks: list | None = None):
        self._engine = engine_fn
        self._root = data_dir / "agent" / "bench"
        self._protected = protected
        self._tasks = tasks if tasks is not None else bench_tasks.TASKS
        self._task: asyncio.Task | None = None
        self._cancel = False
        self._reply: str | None = None  # the turn running now, for cancel
        self.progress: dict[str, Any] | None = None  # {run_id, done, total, task}

    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self, provider: str, model: str) -> str:
        if self.busy():
            raise AppError("BENCH_BUSY", 409)
        with Session(self._engine()) as s:
            if not agent_config.read(s).enabled:
                raise AppError("AGENT_DISABLED", 409)
            row = AgentBenchRun(provider=provider, model=model, total=len(self._tasks))
            s.add(row)
            s.commit()
            run_id = row.id
        self._cancel = False
        self._task = asyncio.create_task(self._run(run_id, provider, model))
        return run_id

    def cancel(self) -> None:
        self._cancel = True
        if self._reply:
            request_stop(self._reply)

    def shutdown(self) -> None:
        if self.busy():
            self.cancel()
            self._task.cancel()  # type: ignore[union-attr]

    async def wait(self) -> None:
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    def _save(self, run_id: str, **fields) -> None:
        with Session(self._engine()) as s:
            row = s.get(AgentBenchRun, run_id)
            if row is None:
                return
            for k, v in fields.items():
                setattr(row, k, v)
            s.add(row)
            s.commit()

    async def _run(self, run_id: str, provider_name: str, model: str) -> None:
        results: list[dict] = []
        status, error = "finished", None
        try:
            with Session(self._engine()) as s:
                provider = get_provider(provider_name, s)
            if not await provider.supports_tools(model):
                raise AppError("TOOL_CALLING_UNSUPPORTED", 409, model=model)
            for i, task in enumerate(self._tasks):
                if self._cancel:
                    status = "cancelled"
                    break
                self.progress = {"run_id": run_id, "done": i, "total": len(self._tasks), "task": task.id}
                results.append(await self._one(run_id, task, provider, model))
                passed = sum(r["passed"] for r in results)
                self._save(run_id, results_json=json.dumps(results, ensure_ascii=False), passed=passed)
        except AppError as e:
            status, error = "failed", e.body()["error"]
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception as e:  # noqa: BLE001 - shown in the run, logged in full
            log.exception("Readiness test failed")
            status, error = "failed", {"code": "BENCH_FAILED", "params": {"detail": str(e)[:300]}}
        finally:
            self.progress = None
            self._save(
                run_id,
                status=status,
                passed=sum(r["passed"] for r in results),
                results_json=json.dumps(results, ensure_ascii=False),
                error_json=json.dumps(error) if error else None,
                finished_at=now(),
            )
            shutil.rmtree(self._root / run_id, ignore_errors=True)
            try:
                with Session(self._engine()) as s:
                    provider = get_provider(provider_name, s)
                if provider.capabilities().can_unload:
                    await provider.unload(model)
            except AppError:
                pass

    async def _one(self, run_id: str, task, provider, model: str) -> dict:
        sandbox = self._root / run_id / task.id
        shutil.rmtree(sandbox, ignore_errors=True)
        bench_tasks.setup(task, sandbox)
        real = str(sandbox.resolve())
        cfg = agent_config.AgentConfig(
            enabled=True, roots=[real], policy={"T0": "auto", "T1": "ask", "T2": "ask"}, max_steps=TASK_STEPS
        )
        # the sandbox lies inside DATA_DIR (protected for every other use); only it is reachable here
        protected = [p for p in self._protected if not paths.is_within(real, p)]
        prompt = task.prompt.format(root=real)
        engine = self._engine()
        with Session(engine) as s:
            chat = Chat(kind="compare", title=f"Readiness test: {task.id}", agent_mode=True)
            s.add(chat)
            s.flush()
            user = Message(chat_id=chat.id, role="user", content=prompt)
            s.add(user)
            s.flush()
            reply = Message(chat_id=chat.id, parent_id=user.id, role="assistant", status="streaming")
            s.add(reply)
            s.commit()
            chat_id, reply_id = chat.id, reply.id
        run = AgentRun(
            engine=engine,
            provider=provider,
            model=model,
            params=ChatParams(temperature=0.2),
            chat_id=chat_id,
            reply_id=reply_id,
            tools=bench_tools(),
            approvals=Approvals(),
            protected=protected,
            approval_seconds=30.0,
            config_override=cfg,
        )
        answer, why_failed = "", None
        started = time.monotonic()

        async def consume() -> None:
            nonlocal answer, why_failed
            history = with_instruction([{"role": "user", "content": prompt}], cfg)
            async for chunk in agent_reply(run, history, {}):
                event, data = _event(chunk)
                if event == "tool_pending":
                    run.approvals.approve(data["id"], data["args_hash"])
                elif event in ("done", "error"):
                    answer = (data.get("message") or {}).get("content") or ""
                    if event == "error":
                        why_failed = data.get("code")

        self._reply = reply_id
        try:
            await asyncio.wait_for(consume(), TASK_SECONDS)
        except TimeoutError:
            request_stop(reply_id)
            why_failed = "timeout"
        finally:
            self._reply = None
        ok, why = bench_tasks.grade(task, sandbox, answer)
        if not ok and why_failed:
            why = f"{why_failed}: {why}"
        result = {
            "id": task.id,
            "passed": ok,
            "reason": why,
            "steps": run.steps,
            "seconds": round(time.monotonic() - started, 1),
            "answer": answer[:300],
        }
        with Session(engine) as s:  # the hidden chat and its tool calls go
            c = s.get(Chat, chat_id)
            if c:
                c.active_leaf_id = None
                s.add(c)
                s.flush()
                s.delete(c)
                s.commit()
        shutil.rmtree(sandbox, ignore_errors=True)
        return result
