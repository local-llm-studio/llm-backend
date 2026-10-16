"""Background jobs started from HTTP routes really start (found 2026-10-17: a plain `def` route
runs in a worker thread with no event loop, so asyncio.create_task failed and the job stayed
"downloading" or "running" forever)."""

import time

import httpx
import respx

from app.services import images, pyodide


def wait_for(get, done, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = get()
        if done(value):
            return value
        time.sleep(0.05)
    return get()


@respx.mock
def test_python_download_starts_from_the_route(client):
    respx.get(url__startswith=pyodide.BASE_URL).mock(return_value=httpx.Response(404))
    assert client.post("/api/sandbox/python/download").status_code == 200
    status = wait_for(lambda: client.get("/api/sandbox/python/status").json(), lambda s: s["state"] != "downloading")
    assert status["state"] == "failed" and status["error"]["params"]["reason"] == "download_http"


@respx.mock
def test_picture_download_starts_from_the_route(client):
    respx.get(images.ENGINE["url"]).mock(return_value=httpx.Response(404))
    assert client.post("/api/images/download", json={"model": "sd15"}).status_code == 200
    status = wait_for(lambda: client.get("/api/images/status").json(), lambda s: s["state"] != "downloading")
    assert status["state"] == "failed" and status["error"]["params"]["reason"] == "download_http"


def test_readiness_test_starts_from_the_route(client):
    client.put("/api/agent/settings", json={"enabled": True})
    r = client.post("/api/agent/bench", json={"provider": "ollama", "model": "nothing:1b"})
    assert r.status_code == 200
    # no Ollama in tests: the run ends (failed), it does not stay "running"
    runs = wait_for(
        lambda: client.get("/api/agent/bench").json()["runs"], lambda rs: rs and rs[0]["status"] != "running"
    )
    assert runs[0]["status"] == "failed"
