"""The readiness test runner (Phase 10 item 70) with a scripted model, through the real loop."""

import re
from pathlib import Path

import pytest
from sqlmodel import Session, select

from app.agent import admin, bench, bench_tasks
from app.agent import config as agent_config
from app.db import get_engine
from app.models import Chat
from app.providers.base import Capabilities, ChatEvent, Provider, ToolCallRequest


@pytest.fixture(autouse=True)
def not_admin(monkeypatch):
    monkeypatch.setattr(admin, "is_elevated", lambda: False)


class ScriptedModel(Provider):
    """Solves "create" with a real tool call, answers "read" wrongly, never anything else."""

    name = "lmstudio"

    def __init__(self):
        super().__init__("http://localhost:1234")
        self.tools_offered: list[set[str]] = []

    async def stream_chat(self, model, messages, params, tools=None):
        self.tools_offered.append({t["function"]["name"] for t in tools or []})
        prompt = next(m["content"] for m in messages if m["role"] == "user")
        if messages[-1]["role"] == "user" and "hello.txt" in prompt:
            path = re.search(r"(\S+hello\.txt)", prompt).group(1)
            args = {"path": path, "content": "Hello agent"}
            yield ChatEvent(tool_calls=[ToolCallRequest(id="c1", name="create_file", arguments=args)])
        elif messages[-1]["role"] == "user":
            yield ChatEvent(text="The code is 1234.")
        else:
            yield ChatEvent(text="Done.")
        yield ChatEvent(done=True)

    def capabilities(self):
        return Capabilities(tool_calling=True)

    async def supports_tools(self, model):
        return True


def tasks(*ids):
    return [t for t in bench_tasks.TASKS if t.id in ids]


@pytest.fixture
def runner(client, monkeypatch):
    model = ScriptedModel()
    monkeypatch.setattr(bench, "get_provider", lambda name, session: model)
    state = client.app.state
    r = bench.BenchRunner(get_engine, state.cfg.data_dir, state.agent_protected, tasks=tasks("create", "read"))
    state.bench = r
    return r, model


def enable_agent(on=True):
    with Session(get_engine()) as s:
        agent_config.write(s, {"enabled": on}, [], Path("."), elevated=False)


async def test_a_run_scores_each_task_and_cleans_up(client, runner):
    r, model = runner
    enable_agent()
    run_id = r.start("lmstudio", "m")
    await r.wait()
    [run] = client.get("/api/agent/bench").json()["runs"]
    assert run["id"] == run_id and run["status"] == "finished"
    assert (run["passed"], run["total"]) == (1, 2)
    by_id = {x["id"]: x for x in run["results"]}
    assert by_id["create"]["passed"] is True and by_id["create"]["steps"] == 1
    assert by_id["read"]["passed"] is False and "4821" in by_id["read"]["reason"]
    # only T0 and T2 tools were offered: nothing opens apps, deletes or runs commands
    assert all(not (names & {"delete", "run_command", "open_app", "open_url"}) for names in model.tools_offered)
    assert {"read_text_file", "edit_file", "grep_files"} <= model.tools_offered[0]
    # the sandbox and the hidden chats are gone
    assert not (client.app.state.cfg.data_dir / "agent" / "bench" / run_id).exists()
    with Session(get_engine()) as s:
        assert s.exec(select(Chat).where(Chat.title.startswith("Readiness test"))).first() is None
    assert client.get("/api/chats").json() == []


async def test_it_needs_agent_mode_on_and_runs_one_at_a_time(client, runner):
    r, _ = runner
    enable_agent(False)
    assert client.post("/api/agent/bench", json={"provider": "lmstudio", "model": "m"}).json()["error"]["code"] == (
        "AGENT_DISABLED"
    )
    enable_agent()
    r.start("lmstudio", "m")
    assert client.post("/api/agent/bench", json={"provider": "lmstudio", "model": "m"}).json()["error"]["code"] == (
        "BENCH_BUSY"
    )
    await r.wait()


async def test_a_model_without_tools_fails_the_run(client, runner, monkeypatch):
    r, model = runner
    enable_agent()

    async def no(m):
        return False

    monkeypatch.setattr(model, "supports_tools", no)
    r.start("lmstudio", "m")
    await r.wait()
    run = client.get("/api/agent/bench").json()["runs"][0]
    assert run["status"] == "failed" and run["error"]["code"] == "TOOL_CALLING_UNSUPPORTED"


def test_unfinished_runs_are_marked_interrupted_at_start(client):
    from app.models import AgentBenchRun

    with Session(get_engine()) as s:
        s.add(AgentBenchRun(provider="lmstudio", model="m", total=20))
        s.commit()
    bench.mark_interrupted(get_engine())
    assert client.get("/api/agent/bench").json()["runs"][0]["status"] == "interrupted"


async def test_approvals_are_granted_but_nothing_outside_the_sandbox_is_reachable(client, monkeypatch):
    """The test grants every approval, so the sandbox must be the only place the model can touch."""
    data = client.app.state.cfg.data_dir
    target = data / "escape.txt"

    class Escaper(ScriptedModel):
        async def stream_chat(self, model, messages, params, tools=None):
            if messages[-1]["role"] == "user":
                args = {"path": str(target), "content": "out"}
                yield ChatEvent(tool_calls=[ToolCallRequest(id="c1", name="create_file", arguments=args)])
            else:
                yield ChatEvent(text="Done.")
            yield ChatEvent(done=True)

    monkeypatch.setattr(bench, "get_provider", lambda name, session: Escaper())
    state = client.app.state
    r = bench.BenchRunner(get_engine, data, state.agent_protected, tasks=tasks("create"))
    enable_agent()
    r.start("lmstudio", "m")
    await r.wait()
    assert not target.exists()
    with Session(get_engine()) as s:
        from app.models import AgentBenchRun

        run = s.exec(select(AgentBenchRun)).first()
        assert run.passed == 0


def test_a_finished_readiness_test_can_be_deleted_but_not_a_running_one(client):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import AgentBenchRun

    with Session(get_engine()) as s:
        s.add(AgentBenchRun(id="done1", provider="lmstudio", model="qwen3-4b", status="finished", total=20))
        s.add(AgentBenchRun(id="busy1", provider="lmstudio", model="qwen3-8b", status="running", total=20))
        s.commit()
    assert client.delete("/api/agent/bench/busy1").json()["error"]["code"] == "BENCH_RUNNING"
    assert client.delete("/api/agent/bench/done1").json() == {"deleted": "done1"}
    assert [r["id"] for r in client.get("/api/agent/bench").json()["runs"]] == ["busy1"]
    assert client.delete("/api/agent/bench/done1").status_code == 404
