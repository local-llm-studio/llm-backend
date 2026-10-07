import json

import httpx
import pytest
import respx

from app.errors import AppError
from app.providers.base import ChatParams
from app.providers.lmstudio import LMStudioProvider
from app.providers.ollama import OllamaProvider

OLLAMA = "http://localhost:11434"
LMS = "http://localhost:1234"


async def collect(agen):
    return [ev async for ev in agen]


def ndjson(*objs):
    return "\n".join(json.dumps(o) for o in objs) + "\n"


@respx.mock
async def test_ollama_list_models_and_loaded():
    respx.get(f"{OLLAMA}/api/tags").respond(json={"models": [{"name": "a:1b", "size": 123}, {"name": "b:7b"}]})
    respx.get(f"{OLLAMA}/api/ps").respond(json={"models": [{"name": "a:1b"}]})
    p = OllamaProvider(OLLAMA)
    models = await p.list_models()
    assert [(m.name, m.size_bytes) for m in models] == [("a:1b", 123), ("b:7b", None)]
    assert await p.list_loaded() == ["a:1b"]


@respx.mock
async def test_ollama_stream_and_stats():
    route = respx.post(f"{OLLAMA}/api/chat").respond(
        text=ndjson(
            {"message": {"content": "สวัส"}, "done": False},
            {"message": {"content": "ดี"}, "done": False},
            {
                "message": {"content": ""},
                "done": True,
                "eval_count": 20,
                "eval_duration": 2_000_000_000,
                "prompt_eval_count": 30,
            },
        )
    )
    events = await collect(
        OllamaProvider(OLLAMA).stream_chat(
            "a:1b", [{"role": "user", "content": "hi"}], ChatParams(temperature=0.5, num_ctx=4096)
        )
    )
    assert "".join(e.text for e in events) == "สวัสดี"
    final = events[-1]
    assert final.done and final.tokens_per_sec == 10.0 and final.prompt_tokens == 30
    sent = json.loads(route.calls[0].request.content)
    assert sent["options"] == {"temperature": 0.5, "num_ctx": 4096}
    assert sent["stream"] is True


@respx.mock
async def test_ollama_model_not_found():
    respx.post(f"{OLLAMA}/api/chat").respond(404, json={"error": "model 'x' not found"})
    with pytest.raises(AppError) as e:
        await collect(OllamaProvider(OLLAMA).stream_chat("x", [], ChatParams()))
    assert e.value.code == "MODEL_NOT_FOUND" and e.value.params["model"] == "x"


@respx.mock
async def test_ollama_unreachable():
    respx.get(f"{OLLAMA}/api/tags").mock(side_effect=httpx.ConnectError("refused"))
    p = OllamaProvider(OLLAMA)
    with pytest.raises(AppError) as e:
        await p.list_models()
    assert e.value.code == "PROVIDER_UNREACHABLE" and e.value.params == {"provider": "ollama", "url": OLLAMA}
    assert await p.ping() is False


@respx.mock
async def test_lmstudio_list_and_stream_with_usage():
    respx.get(f"{LMS}/api/v1/models").respond(404)  # LM Studio before 0.4.0
    respx.get(f"{LMS}/v1/models").respond(json={"data": [{"id": "qwen-7b"}]})
    sse = (
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
        "data: [DONE]\n\n"
    )
    route = respx.post(f"{LMS}/v1/chat/completions").respond(text=sse)
    p = LMStudioProvider(LMS)
    assert [m.name for m in await p.list_models()] == ["qwen-7b"]
    events = await collect(p.stream_chat("qwen-7b", [], ChatParams(max_tokens=50, num_ctx=8192)))
    assert "".join(e.text for e in events) == "Hello"
    assert events[-1].done and events[-1].completion_tokens == 2
    sent = json.loads(route.calls[0].request.content)
    assert sent["max_tokens"] == 50 and "num_ctx" not in sent


@respx.mock
async def test_lmstudio_unreachable():
    respx.post(f"{LMS}/v1/chat/completions").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(AppError) as e:
        await collect(LMStudioProvider(LMS).stream_chat("m", [], ChatParams()))
    assert e.value.code == "PROVIDER_UNREACHABLE"


@respx.mock
async def test_lmstudio_native_api():
    respx.get(f"{LMS}/api/v1/models").respond(
        json={
            "models": [
                {
                    "type": "llm",
                    "key": "google/gemma-3-4b",
                    "size_bytes": 3_000_000_000,
                    "loaded_instances": [{"id": "google/gemma-3-4b", "config": {"context_length": 4096}}],
                },
                {"type": "llm", "key": "qwen/qwen3-8b", "size_bytes": 5_000_000_000, "loaded_instances": []},
                {"type": "embedding", "key": "nomic-embed", "size_bytes": 80_000_000, "loaded_instances": []},
            ]
        }
    )
    p = LMStudioProvider(LMS)
    assert not p.capabilities().can_list_loaded  # unknown until the server has been asked
    models = await p.list_models()
    assert [(m.name, m.size_bytes) for m in models] == [
        ("google/gemma-3-4b", 3_000_000_000),
        ("qwen/qwen3-8b", 5_000_000_000),
    ]
    caps = p.capabilities()
    assert caps.can_list_loaded and caps.can_unload and caps.can_pull
    assert not caps.can_delete and not caps.context_per_request
    assert await p.list_loaded() == ["google/gemma-3-4b"]


@respx.mock
async def test_lmstudio_old_version_cannot_list_loaded():
    respx.get(f"{LMS}/api/v1/models").respond(404)
    with pytest.raises(AppError) as e:
        await LMStudioProvider(LMS).list_loaded()
    assert e.value.code == "NOT_SUPPORTED"


def test_capabilities_are_honest():
    o, lms = OllamaProvider(OLLAMA).capabilities(), LMStudioProvider(LMS).capabilities()
    assert o.can_pull and o.can_list_loaded and o.can_unload and o.context_per_request
    assert not (lms.can_pull or lms.can_delete or lms.can_list_loaded or lms.can_unload or lms.context_per_request)
    # Both chat APIs accept tools; whether a model can use them is checked per model (supports_tools).
    assert o.tool_calling and lms.tool_calling


@respx.mock
async def test_provider_http_error_keeps_status_and_detail():
    msg = "CreateFile E:/models/manifests-v2/x: untrusted mount point"
    respx.post(f"{OLLAMA}/api/chat").respond(500, json={"error": msg})
    respx.get(f"{LMS}/api/v1/models").respond(503, text="busy")
    with pytest.raises(AppError) as e:
        await collect(OllamaProvider(OLLAMA).stream_chat("a:1b", [], ChatParams()))
    assert e.value.code == "PROVIDER_HTTP_ERROR" and e.value.status == 502
    assert e.value.params["http_status"] == 500 and "untrusted mount point" in e.value.params["detail"]
    with pytest.raises(AppError) as e:
        await LMStudioProvider(LMS).list_models()
    assert e.value.params == {"provider": "lmstudio", "http_status": 503, "detail": "busy"}


@respx.mock
async def test_reasoning_deltas_are_separate_from_content():
    sse = (
        'data: {"choices":[{"delta":{"role":"assistant","reasoning_content":"Let me think"}}]}\n\n'
        'data: {"choices":[{"delta":{"reasoning_content":"..."}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Hi!"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(f"{LMS}/v1/chat/completions").respond(text=sse)
    events = await collect(LMStudioProvider(LMS).stream_chat("m", [], ChatParams()))
    assert [e.reasoning for e in events if e.reasoning] == ["Let me think", "..."]
    assert "".join(e.text for e in events) == "Hi!"

    respx.post(f"{OLLAMA}/api/chat").respond(
        text=ndjson(
            {"message": {"thinking": "hmm", "content": ""}, "done": False},
            {"message": {"content": "Hello"}, "done": False},
            {"done": True},
        )
    )
    events = await collect(OllamaProvider(OLLAMA).stream_chat("m", [], ChatParams()))
    assert [e.reasoning for e in events if e.reasoning] == ["hmm"]
    assert "".join(e.text for e in events) == "Hello"
