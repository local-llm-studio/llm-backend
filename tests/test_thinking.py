"""Thinking on/off (PHASE12.md item 90)."""

import json

import respx

from app.providers.base import NO_THINK, ChatParams, without_thinking
from app.providers.lmstudio import LMStudioProvider
from app.providers.ollama import OllamaProvider
from tests.test_providers import LMS, OLLAMA, collect, ndjson

DONE = ndjson({"message": {"content": "hi"}, "done": False}, {"message": {"content": ""}, "done": True})
SSE = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'


def test_the_switch_joins_the_system_message():
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "q"}]
    assert without_thinking(msgs)[0]["content"] == f"Be brief.\n\n{NO_THINK}"
    assert msgs[0]["content"] == "Be brief."  # the original list is left as it was
    assert without_thinking([{"role": "user", "content": "q"}])[0] == {"role": "system", "content": NO_THINK}


@respx.mock
async def test_ollama_turns_thinking_off_only_where_the_model_can_think():
    route = respx.post(f"{OLLAMA}/api/chat").respond(text=DONE)
    show = respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion", "thinking"]})
    p = OllamaProvider(OLLAMA)
    await collect(p.stream_chat("qwen3:8b", [{"role": "user", "content": "q"}], ChatParams(think="off")))
    sent = json.loads(route.calls[-1].request.content)
    assert sent["think"] is False and sent["messages"][0]["content"] == NO_THINK
    show.respond(json={"capabilities": ["completion"]})
    p = OllamaProvider(OLLAMA)
    await collect(p.stream_chat("llama3:8b", [{"role": "user", "content": "q"}], ChatParams(think="off")))
    assert "think" not in json.loads(route.calls[-1].request.content)
    await collect(p.stream_chat("llama3:8b", [{"role": "user", "content": "q"}], ChatParams()))
    sent = json.loads(route.calls[-1].request.content)
    assert "think" not in sent and sent["messages"] == [{"role": "user", "content": "q"}]


@respx.mock
async def test_lmstudio_gets_the_qwen_switch():
    route = respx.post(f"{LMS}/v1/chat/completions").respond(text=SSE)
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "q"}]
    await collect(LMStudioProvider(LMS).stream_chat("qwen3-8b", msgs, ChatParams(think="off")))
    assert json.loads(route.calls[-1].request.content)["messages"][0]["content"].endswith(NO_THINK)


def test_the_chat_param_is_checked(client):
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    assert client.patch(url, json={"params": {"think": "off"}}).json()["params"] == {"think": "off"}
    # Phase 14: "auto" is its own mode (the app decides per question); "on" is stored as no param
    assert client.patch(url, json={"params": {"think": "auto"}}).json()["params"] == {"think": "auto"}
    assert client.patch(url, json={"params": {"think": "on"}}).json()["params"] == {}
    assert client.patch(url, json={"params": {"think": "deep"}}).status_code == 400
