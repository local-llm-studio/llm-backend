"""Agent mode over HTTP and the providers' tool-call streaming (Phase 6 step 1)."""

import json
import threading
import time

import pytest
import respx
from sqlmodel import Session, select

from app.agent import admin, paths
from app.agent import tools as agent_tools
from app.agent.tools import Tool
from app.db import get_engine
from app.models import ToolCall
from app.providers.base import ChatParams
from app.providers.lmstudio import LMStudioProvider
from app.providers.ollama import OllamaProvider
from app.routers import chats as chats_router
from tests.test_agent_core import FakeProvider, call
from tests.test_chats_streaming import parse_sse

OLLAMA = "http://localhost:11434"
LMS = "http://localhost:1234"


@pytest.fixture(autouse=True)
def not_admin(monkeypatch):
    monkeypatch.setattr(admin, "is_elevated", lambda: False)


async def collect(agen):
    return [ev async for ev in agen]


# --- providers -----------------------------------------------------------------------------

TOOLS = [{"type": "function", "function": {"name": "list_dir", "description": "", "parameters": {"type": "object"}}}]


@respx.mock
async def test_ollama_sends_tools_and_reads_tool_calls():
    lines = [
        {
            "message": {
                "content": "",
                "tool_calls": [{"function": {"name": "list_dir", "arguments": {"path": "E:\\a"}}}],
            }
        },
        {"done": True, "eval_count": 3, "eval_duration": 1_000_000_000},
    ]
    route = respx.post(f"{OLLAMA}/api/chat").respond(text="\n".join(json.dumps(x) for x in lines) + "\n")
    p = OllamaProvider(OLLAMA)
    events = await collect(p.stream_chat("m", [{"role": "user", "content": "hi"}], ChatParams(), tools=TOOLS))
    assert json.loads(route.calls[0].request.content)["tools"] == TOOLS
    [tc] = [c for e in events for c in e.tool_calls]
    assert (tc.name, tc.arguments) == ("list_dir", {"path": "E:\\a"}) and tc.id
    # Sent back in Ollama's own format.
    assert p.assistant_tool_message("", [tc])["tool_calls"] == [
        {"function": {"name": "list_dir", "arguments": {"path": "E:\\a"}}}
    ]
    assert p.tool_result_message(tc, "x") == {"role": "tool", "content": "x", "tool_name": "list_dir"}
    # Without tools the request has none.
    await collect(p.stream_chat("m", [], ChatParams()))
    assert "tools" not in json.loads(route.calls[1].request.content)


@respx.mock
async def test_lmstudio_joins_streamed_tool_call_pieces():
    chunks = [
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_9", "function": {"name": "list_"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "dir", "arguments": '{"pa'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'th": "E:\\\\a"}'}}]}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [{"index": 1, "id": "call_10", "function": {"name": "x", "arguments": "{bad"}}]
                    }
                }
            ]
        },
        {
            "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7},
        },
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    route = respx.post(f"{LMS}/v1/chat/completions").respond(text=body)
    p = LMStudioProvider(LMS)
    events = await collect(p.stream_chat("m", [], ChatParams(), tools=TOOLS))
    assert json.loads(route.calls[0].request.content)["tools"] == TOOLS
    calls = [c for e in events for c in e.tool_calls]
    assert [(c.id, c.name, c.arguments) for c in calls] == [
        ("call_9", "list_dir", {"path": "E:\\a"}),
        ("call_10", "x", None),  # not valid JSON: the loop reports it, nothing runs
    ]
    assert events[-1].done and events[-1].completion_tokens == 7
    msg = p.assistant_tool_message("", calls[:1])
    assert msg["tool_calls"][0]["function"] == {"name": "list_dir", "arguments": '{"path": "E:\\\\a"}'}
    assert p.tool_result_message(calls[0], "r") == {"role": "tool", "tool_call_id": "call_9", "content": "r"}


@respx.mock
async def test_supports_tools_per_model():
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion", "tools"]})
    assert await OllamaProvider(OLLAMA).supports_tools("qwen3:8b")
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion"]})
    assert not await OllamaProvider(OLLAMA).supports_tools("gemma3:4b")
    models = {
        "models": [
            {"key": "google/gemma-4-e2b", "type": "llm", "capabilities": {"trained_for_tool_use": True}},
            {"key": "old-model", "type": "llm", "capabilities": {"trained_for_tool_use": False}},
            {"key": "plain", "type": "llm"},
        ]
    }
    respx.get(f"{LMS}/api/v1/models").respond(json=models)
    lms = LMStudioProvider(LMS)
    assert await lms.supports_tools("google/gemma-4-e2b")
    assert not await lms.supports_tools("old-model")
    assert not await lms.supports_tools("plain")
    assert not await lms.supports_tools("missing")
    respx.get(f"{LMS}/api/v1/models").respond(404)  # older LM Studio: unknown, so no
    assert not await lms.supports_tools("google/gemma-4-e2b")


# --- settings ------------------------------------------------------------------------------


def test_agent_settings_are_off_by_default_and_not_in_general_settings(client):
    r = client.get("/api/agent").json()
    s = r["settings"]
    assert (s["enabled"], s["roots"], s["apps"], s["run_command"], s["web_fetch"]) == (False, [], [], False, False)
    assert s["policy"] == {"T0": "ask", "T1": "ask", "T2": "ask"} and s["max_steps"] == 8
    assert r["elevated"] is False and r["approval_seconds"] == 120
    # The general settings route cannot reach the agent's row.
    r = client.patch("/api/settings", json={"agent.config": {"enabled": True}})
    assert r.status_code == 400 and r.json()["error"]["code"] == "UNKNOWN_SETTING"
    assert "agent.config" not in client.get("/api/settings").json()["values"]


def test_agent_settings_validation(client, cfg, tmp_path):
    # pytest's temp folder is under AppData, which is protected; keep the rest of the list.
    state = client.app.state
    state.agent_protected = [f for f in state.agent_protected if not paths.is_within(str(tmp_path), f)]
    work = tmp_path / "work"
    work.mkdir()
    r = client.put("/api/agent/settings", json={"enabled": True, "roots": [str(work), str(work).upper()]})
    assert r.status_code == 200, r.text
    assert r.json()["settings"]["roots"] == [str(work)]  # duplicates (any case) dropped
    bad = [
        ({"roots": ["C:\\"]}, "PATH_NOT_ALLOWED"),
        ({"roots": [str(cfg.data_dir)]}, "PATH_NOT_ALLOWED"),
        ({"roots": [str(cfg.data_dir / "chat_logs")]}, "PATH_NOT_ALLOWED"),
        ({"roots": [str(tmp_path)]}, "PATH_NOT_ALLOWED"),  # holds the data folder
        ({"roots": ["relative\\dir"]}, "PATH_NOT_ALLOWED"),
        ({"roots": [str(tmp_path / "missing")]}, "PATH_NOT_FOUND"),
        ({"roots": ["\\\\server\\share"]}, "PATH_NOT_ALLOWED"),
        ({"policy": {"T0": "auto", "T3": "auto"}}, "INVALID_SETTING"),
        ({"policy": {"T1": "auto"}}, "INVALID_SETTING"),
        ({"max_steps": 50}, "INVALID_SETTING"),
        ({"enabled": "yes"}, "INVALID_SETTING"),
        ({"apps": [{"name": "Notes", "path": str(work / "notes.txt")}]}, "APP_NOT_ALLOWED"),
        ({"surprise": 1}, "UNKNOWN_SETTING"),
    ]
    for body, code in bad:
        r = client.put("/api/agent/settings", json=body)
        assert r.json()["error"]["code"] == code, (body, r.text)
    assert client.get("/api/agent").json()["settings"]["roots"] == [str(work)]  # nothing half-applied
    exe = work / "tool.exe"
    exe.write_bytes(b"MZ")
    r = client.put("/api/agent/settings", json={"apps": [{"name": "Tool", "path": str(exe)}]})
    [app] = r.json()["settings"]["apps"]
    assert app["name"] == "Tool" and app["path"] == str(exe) and app["id"]


def test_admin_cannot_enable_agent_mode(client, monkeypatch):
    chat = client.post("/api/chats").json()
    monkeypatch.setattr(admin, "is_elevated", lambda: True)
    r = client.put("/api/agent/settings", json={"enabled": True})
    assert r.status_code == 403 and r.json()["error"]["code"] == "AGENT_ADMIN_REFUSED"
    r = client.patch(f"/api/chats/{chat['id']}", json={"agent_mode": True})
    assert r.json()["error"]["code"] == "AGENT_ADMIN_REFUSED"
    assert client.get("/api/agent").json()["elevated"] is True


def test_chat_toggle_needs_the_master_switch(client):
    chat = client.post("/api/chats").json()
    assert chat["agent_mode"] is False
    r = client.patch(f"/api/chats/{chat['id']}", json={"agent_mode": True})
    assert r.status_code == 403 and r.json()["error"]["code"] == "AGENT_DISABLED"
    client.put("/api/agent/settings", json={"enabled": True})
    assert client.patch(f"/api/chats/{chat['id']}", json={"agent_mode": True}).json()["agent_mode"] is True


@respx.mock
def test_chat_agent_state_explains_why_not(client):
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "gemma3:4b"})
    assert client.get(f"/api/chats/{chat['id']}/agent").json()["reason"] == "AGENT_DISABLED"
    client.put("/api/agent/settings", json={"enabled": True})
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion"]})
    r = client.get(f"/api/chats/{chat['id']}/agent").json()
    assert r == {"available": False, "reason": "TOOL_CALLING_UNSUPPORTED", "enabled": True}
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion", "tools"]})
    assert client.get(f"/api/chats/{chat['id']}/agent").json()["available"] is True


@respx.mock
def test_unsupported_model_replies_without_tools(client):
    route = respx.post(f"{OLLAMA}/api/chat").respond(text=json.dumps({"message": {"content": "hi"}, "done": True}))
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion"]})
    client.put("/api/agent/settings", json={"enabled": True})
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "m", "agent_mode": True})
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "list my files"}).text)
    assert events[0][1]["agent"] == {"available": False, "reason": "TOOL_CALLING_UNSUPPORTED", "enabled": True}
    assert events[-1][0] == "done" and "tools" not in json.loads(route.calls[0].request.content)


def test_approve_and_deny_need_a_waiting_call(client):
    r = client.post("/api/agent/calls/nope/approve", json={"args_hash": "a" * 64})
    assert r.status_code == 404 and r.json()["error"]["code"] == "APPROVAL_NOT_FOUND"
    assert client.post("/api/agent/calls/nope/deny").json()["error"]["code"] == "APPROVAL_NOT_FOUND"
    assert client.post("/api/agent/calls/x/approve", json={"args_hash": "short"}).status_code == 422


# --- end to end over HTTP ------------------------------------------------------------------


def _fake_tool(ran):
    async def run(args, ctx):
        ran.append(args)
        return "deleted (fake)"

    schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    return Tool("fake_delete", "T3", "fake", schema, run=run, preview=lambda a, c: {"path": a["path"]})


def _wait_for_pending(engine, timeout=5.0) -> ToolCall:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        with Session(engine) as s:
            row = s.exec(select(ToolCall).where(ToolCall.status == "pending")).first()
            if row and row.args_hash:
                return row
        time.sleep(0.02)
    raise AssertionError("no pending call")


def _start_turn(client, monkeypatch, provider, voice=False):
    monkeypatch.setattr(chats_router, "get_provider", lambda name, session: provider)
    client.put("/api/agent/settings", json={"enabled": True})
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "m", "agent_mode": True})
    box: dict = {}

    def send():
        body = {"content": "delete a.txt", "source": "voice" if voice else "text"}
        box["events"] = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json=body).text)

    thread = threading.Thread(target=send)
    thread.start()
    return chat, box, thread


def test_http_turn_waits_for_approval_and_audits_it(client, monkeypatch):
    ran: list = []
    monkeypatch.setitem(agent_tools.REGISTRY, "fake_delete", _fake_tool(ran))
    chat, box, thread = _start_turn(client, monkeypatch, FakeProvider([call("fake_delete", {"path": "a.txt"})]))
    row = _wait_for_pending(get_engine())
    assert row.source == "text" and ran == []
    r = client.post(f"/api/agent/calls/{row.id}/approve", json={"args_hash": "0" * 64})
    assert r.status_code == 409 and r.json()["error"]["code"] == "APPROVAL_MISMATCH"
    r = client.post(f"/api/agent/calls/{row.id}/approve", json={"args_hash": row.args_hash})
    assert r.status_code == 200, r.text
    thread.join(10)
    names = [e for e, _ in box["events"]]
    assert names[:4] == ["start", "tool_pending", "tool_running", "tool_result"] and names[-1] == "done"
    assert ran == [{"path": "a.txt"}]
    # The chat shows the call under the reply; the Activity log lists and exports it.
    detail = client.get(f"/api/chats/{chat['id']}").json()
    [tc] = detail["messages"][-1]["tool_calls"]
    assert (tc["tool"], tc["status"], tc["decision"], tc["tier"]) == ("fake_delete", "done", "user", "T3")
    log = client.get("/api/agent/calls", params={"status": "done"}).json()
    assert log["total"] == 1 and log["items"][0]["chat_title"] == "delete a.txt"
    assert client.get("/api/agent/calls", params={"tier": "T9"}).json()["error"]["code"] == "INVALID_PARAM"
    export = client.get("/api/agent/calls/export").json()
    assert json.loads(export["content"].splitlines()[0])["tool"] == "fake_delete"
    assert client.delete("/api/agent/calls").json() == {"deleted": 1}
    assert client.get("/api/agent/calls").json()["total"] == 0


def test_http_kill_switch_while_waiting(client, monkeypatch):
    ran: list = []
    monkeypatch.setitem(agent_tools.REGISTRY, "fake_delete", _fake_tool(ran))
    chat, box, thread = _start_turn(client, monkeypatch, FakeProvider([call("fake_delete", {"path": "a"})]), voice=True)
    row = _wait_for_pending(get_engine())
    assert row.source == "voice"
    client.put("/api/agent/settings", json={"enabled": False})
    thread.join(10)
    assert box["events"][-1][1]["message"]["status"] == "stopped" and ran == []
    r = client.post(f"/api/agent/calls/{row.id}/approve", json={"args_hash": row.args_hash})
    assert r.status_code == 404  # too late: nothing runs
    with Session(get_engine()) as s:
        assert s.get(ToolCall, row.id).status == "cancelled"


def test_http_chat_toggle_off_stops_the_turn(client, monkeypatch):
    ran: list = []
    monkeypatch.setitem(agent_tools.REGISTRY, "fake_delete", _fake_tool(ran))
    chat, box, thread = _start_turn(client, monkeypatch, FakeProvider([call("fake_delete", {"path": "a"})]))
    row = _wait_for_pending(get_engine())
    client.patch(f"/api/chats/{chat['id']}", json={"agent_mode": False})
    thread.join(10)
    assert box["events"][-1][1]["message"]["status"] == "stopped" and ran == []
    with Session(get_engine()) as s:
        assert s.get(ToolCall, row.id).status == "cancelled"


def test_status_tells_how_big_the_tool_descriptions_are(client):
    import json as _json

    from app.agent import config as agent_config
    from app.agent.tools import REGISTRY

    status = client.get("/api/agent").json()
    settings = {k: v for k, v in status["settings"].items() if k != "spotify_secret_set"}
    cfg = agent_config.AgentConfig(**settings)
    expected = len(_json.dumps([t.spec() for t in REGISTRY.values() if t.enabled(cfg)], ensure_ascii=False))
    assert status["tool_spec_chars"] == expected
