"""run_python: the model runs code in the browser sandbox (PHASE12.md item 97; threat model T-17)."""

import asyncio

from app.agent import builtin, loop
from app.agent import config as agent_config
from app.agent.client_exec import ClientExec
from app.agent.tools import REGISTRY, available
from tests.test_agent_core import FakeProvider, call, drive, rows, setup


def tools():
    return {"run_python": REGISTRY["run_python"]}


async def test_the_app_runs_it_and_the_model_gets_the_output(client):
    provider = FakeProvider([call("run_python", {"code": "print(6*7)"}), []])
    bridge = ClientExec()
    run = setup(client, provider, tools(), policy_={"T0": "auto"}, client_exec=bridge)
    seen = {}

    def on_event(ev, data):
        if ev == "tool_client_exec":
            seen.update(data)
            # the app answers a moment later; a wrong nonce is refused first
            assert bridge.resolve(data["id"], "wrong-nonce-xx", {"stdout": "hack"}) is False
            asyncio.get_running_loop().call_later(
                0.01, bridge.resolve, data["id"], data["nonce"], {"stdout": "42\n", "images": ["png"]}
            )

    await drive(run, on_event)
    assert seen["tool"] == "run_python" and seen["args"] == {"code": "print(6*7)"}
    sent = provider.sent[-1]["messages"][-1]["content"]
    assert "Output:\n42" in sent and "1 chart(s)" in sent and "<untrusted_tool_result" in sent
    assert rows(run)[0].status == "done" and run.tainted is True
    assert bridge.resolve(seen["id"], seen["nonce"], {}) is False  # used once


async def test_no_app_or_no_answer_fails_cleanly(client, monkeypatch):
    provider = FakeProvider([call("run_python", {"code": "1"}), []])
    run = setup(client, provider, tools(), policy_={"T0": "auto"})  # no bridge: e.g. a background task
    await drive(run)
    assert rows(run)[0].status == "failed" and "PYTHON_NO_BROWSER" in rows(run)[0].error_json
    monkeypatch.setattr(REGISTRY["run_python"], "timeout", 0.05)
    provider = FakeProvider([call("run_python", {"code": "while True: pass"}), []])
    run = setup(client, provider, tools(), policy_={"T0": "auto"}, client_exec=ClientExec())
    await drive(run)
    assert "PYTHON_TIMEOUT" in rows(run)[-1].error_json


def test_offered_only_when_python_is_installed_and_never_in_tasks(monkeypatch):
    cfg = agent_config.AgentConfig(enabled=True)
    assert "run_python" not in available(cfg)
    monkeypatch.setattr(builtin, "python_ready", lambda: True)
    assert "run_python" in available(cfg) and "run_python" not in available(cfg, task=True)


def test_output_for_the_model_is_capped():
    out = loop.client_output({"stdout": "x" * 20_000, "error": "Traceback: boom"})
    assert out.count("x") == 10_000 and "Python error:\nTraceback: boom" in out
    assert loop.client_output({}) == "Done, with no output."


def test_the_result_route_needs_the_waiting_call_and_its_nonce(client):
    r = client.post("/api/agent/calls/nope/client-result", json={"nonce": "n" * 20, "stdout": "x"})
    assert r.status_code == 404
