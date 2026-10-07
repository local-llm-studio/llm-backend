import json
import time

import httpx
import pytest
import respx

from app.errors import AppError
from app.providers import lmstudio
from app.providers.lmstudio import LMStudioProvider
from app.providers.ollama import OllamaProvider
from app.services.pulls import check_model_name

OLLAMA = "http://localhost:11434"
LMS = "http://localhost:1234"


async def collect(agen):
    return [p async for p in agen]


def ndjson(*objs):
    return "\n".join(json.dumps(o) for o in objs) + "\n"


@respx.mock
async def test_ollama_pull_sums_layers():
    route = respx.post(f"{OLLAMA}/api/pull").respond(
        text=ndjson(
            {"status": "pulling manifest"},
            {"status": "pulling a", "digest": "a", "total": 100, "completed": 40},
            {"status": "pulling b", "digest": "b", "total": 50, "completed": 10},
            {"status": "pulling a", "digest": "a", "total": 100, "completed": 100},
            {"status": "verifying sha256 digest"},
            {"status": "success"},
        )
    )
    progress = await collect(OllamaProvider(OLLAMA).pull("a:1b"))
    assert json.loads(route.calls[0].request.content) == {"model": "a:1b", "stream": True}
    assert [(p.completed, p.total, p.done) for p in progress] == [
        (None, None, False),
        (40, 100, False),
        (50, 150, False),
        (110, 150, False),
        (110, 150, False),
        (150, 150, True),
    ]


@respx.mock
async def test_ollama_pull_error_line_and_unknown_model():
    respx.post(f"{OLLAMA}/api/pull").respond(text=ndjson({"error": "pull model manifest: file does not exist"}))
    with pytest.raises(AppError) as e:
        await collect(OllamaProvider(OLLAMA).pull("nope"))
    assert e.value.code == "PULL_FAILED" and "does not exist" in e.value.params["detail"]


@respx.mock
async def test_ollama_delete_and_unload():
    delete = respx.delete(f"{OLLAMA}/api/delete").respond(200)
    unload = respx.post(f"{OLLAMA}/api/generate").respond(200, json={"done": True})
    p = OllamaProvider(OLLAMA)
    await p.delete_model("a:1b")
    await p.unload("a:1b")
    assert json.loads(delete.calls[0].request.content) == {"model": "a:1b"}
    assert json.loads(unload.calls[0].request.content) == {"model": "a:1b", "keep_alive": 0}
    respx.delete(f"{OLLAMA}/api/delete").respond(404, text='{"error":"model not found"}')
    with pytest.raises(AppError) as e:
        await p.delete_model("x")
    assert e.value.code == "MODEL_NOT_FOUND"


@respx.mock
async def test_lmstudio_download_polls_status(monkeypatch):
    monkeypatch.setattr(lmstudio, "POLL_SECONDS", 0)
    start = respx.post(f"{LMS}/api/v1/models/download").respond(
        json={"job_id": "job_1", "status": "downloading", "total_size_bytes": 1000}
    )
    respx.get(f"{LMS}/api/v1/models/download/status/job_1").mock(
        side_effect=[
            httpx.Response(200, json={"job_id": "job_1", "status": "downloading", "downloaded_bytes": 300}),
            httpx.Response(200, json={"job_id": "job_1", "status": "completed", "downloaded_bytes": 1000}),
        ]
    )
    progress = await collect(LMStudioProvider(LMS).pull("google/gemma-4-e2b"))
    assert json.loads(start.calls[0].request.content) == {"model": "google/gemma-4-e2b"}
    assert [(p.completed, p.total, p.done) for p in progress] == [
        (None, 1000, False),
        (300, 1000, False),
        (1000, 1000, True),
    ]


@respx.mock
async def test_lmstudio_already_downloaded_and_failed(monkeypatch):
    monkeypatch.setattr(lmstudio, "POLL_SECONDS", 0)
    respx.post(f"{LMS}/api/v1/models/download").respond(json={"status": "already_downloaded"})
    assert [p.done for p in await collect(LMStudioProvider(LMS).pull("m"))] == [True]

    respx.post(f"{LMS}/api/v1/models/download").respond(json={"job_id": "j", "status": "downloading"})
    respx.get(f"{LMS}/api/v1/models/download/status/j").respond(json={"job_id": "j", "status": "failed"})
    with pytest.raises(AppError) as e:
        await collect(LMStudioProvider(LMS).pull("m"))
    assert e.value.code == "PULL_FAILED"


@respx.mock
async def test_lmstudio_unload_every_instance():
    respx.get(f"{LMS}/api/v1/models").respond(
        json={
            "models": [
                {"key": "a", "loaded_instances": [{"id": "a"}, {"id": "a:2"}]},
                {"key": "b", "loaded_instances": [{"id": "b"}]},
            ]
        }
    )
    route = respx.post(f"{LMS}/api/v1/models/unload").respond(json={"instance_id": "x"})
    await LMStudioProvider(LMS).unload("a")
    assert [json.loads(c.request.content) for c in route.calls] == [{"instance_id": "a"}, {"instance_id": "a:2"}]


def test_lmstudio_cannot_delete_or_cancel():
    caps = LMStudioProvider(LMS).capabilities()
    assert not caps.can_delete and not caps.can_cancel_pull
    assert OllamaProvider(OLLAMA).capabilities().can_cancel_pull


def test_model_name_check():
    assert check_model_name("  hf.co/user/model:Q4_K_M ") == "hf.co/user/model:Q4_K_M"
    assert check_model_name("https://huggingface.co/user/repo") == "https://huggingface.co/user/repo"
    for bad in ("", "a b", "x\ny", "x" * 301):
        with pytest.raises(AppError):
            check_model_name(bad)


def wait_for(client, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        jobs = client.get("/api/pulls").json()
        if predicate(jobs):
            return jobs
        time.sleep(0.05)
    raise AssertionError(jobs)


@respx.mock
def test_pull_routes_progress_and_clear(client):
    respx.post(f"{OLLAMA}/api/pull").respond(
        text=ndjson({"status": "x", "digest": "a", "total": 10, "completed": 10}, {"status": "success"})
    )
    assert client.post("/api/providers/ollama/pull", json={"model": "bad name"}).json()["error"]["code"] == (
        "INVALID_MODEL_NAME"
    )
    job = client.post("/api/providers/ollama/pull", json={"model": "a:1b"}).json()
    assert job["status"] == "running" and job["can_cancel"] is True
    jobs = wait_for(client, lambda js: js and js[0]["status"] == "done")
    assert (jobs[0]["completed"], jobs[0]["total"]) == (10, 10)
    assert client.delete(f"/api/pulls/{job['id']}").json()["id"] == job["id"]
    assert client.get("/api/pulls").json() == []


@respx.mock
def test_pull_route_reports_provider_error(client):
    respx.post(f"{OLLAMA}/api/pull").mock(side_effect=httpx.ConnectError("refused"))
    client.post("/api/providers/ollama/pull", json={"model": "a:1b"})
    jobs = wait_for(client, lambda js: js and js[0]["status"] == "error")
    assert jobs[0]["error"]["code"] == "PROVIDER_UNREACHABLE"


@respx.mock
def test_delete_and_unload_routes(client):
    respx.delete(f"{OLLAMA}/api/delete").respond(200)
    respx.post(f"{OLLAMA}/api/generate").respond(200, json={})
    assert client.post("/api/providers/ollama/models/delete", json={"model": "a:1b"}).json() == {"deleted": "a:1b"}
    assert client.post("/api/providers/ollama/unload", json={"model": "a:1b"}).json() == {"unloaded": "a:1b"}
    r = client.post("/api/providers/lmstudio/models/delete", json={"model": "m"}).json()
    assert r["error"]["code"] == "NOT_SUPPORTED"
