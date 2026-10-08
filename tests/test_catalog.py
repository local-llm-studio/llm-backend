"""Models page catalog: recommended list, Hugging Face search (mocked), download per provider."""

import json
import time

import httpx
import pytest
import respx

from app.errors import AppError
from app.services import catalog

LMS = "http://localhost:1234"
OLLAMA = "http://localhost:11434"


def hf(seen):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/api/models":
            return httpx.Response(
                200,
                json=[
                    {"id": "Qwen/Qwen3-4B-GGUF", "downloads": 5, "likes": 1, "tags": ["gguf", "license:apache-2.0"]},
                    {"id": "../evil", "downloads": 1},
                    {"id": "gpustack/bge-m3-GGUF", "pipeline_tag": "feature-extraction", "tags": []},
                ],
            )
        if request.url.path == "/api/models/unsloth/gemma-4-E2B-it-GGUF":
            return httpx.Response(
                200,
                json={
                    "cardData": {"license": "apache-2.0"},
                    "siblings": [
                        {"rfilename": "gemma-4-E2B-it-Q4_K_M.gguf", "size": 300},
                        {"rfilename": "gemma-4-E2B-it-Q8_0.gguf", "size": 500},
                        {"rfilename": "big/gemma-Q6_K-00001-of-00002.gguf", "size": 200},
                        {"rfilename": "big/gemma-Q6_K-00002-of-00002.gguf", "size": 200},
                        {"rfilename": "mmproj-F16.gguf", "size": 50},
                        {"rfilename": "README.md", "size": 1},
                    ],
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handle)


def test_recommended_list_is_well_formed(client):
    r = client.get("/api/catalog").json()
    assert r["quantization"] == "Q4_K_M" and len(r["models"]) >= 8
    for m in r["models"]:
        assert catalog.REPO.match(m["repo"]) and m["kind"] in ("chat", "embedding") and m["size"] > 0
    assert any(m["kind"] == "embedding" and "multilingual" in m["tags"] for m in r["models"])


def test_search_sends_only_the_words(client):
    seen = []
    client.app.state.catalog_transport = hf(seen)
    r = client.get("/api/catalog/search", params={"q": "  qwen3   4b "}).json()
    assert [x["repo"] for x in r] == ["Qwen/Qwen3-4B-GGUF", "gpustack/bge-m3-GGUF"]  # bad ids dropped
    assert r[0]["license"] == "apache-2.0" and r[1]["kind"] == "embedding"
    q = dict(seen[0].url.params)
    assert q == {"search": "qwen3 4b", "filter": "gguf", "sort": "downloads", "direction": "-1", "limit": "30"}
    assert "cookie" not in seen[0].headers and "authorization" not in seen[0].headers
    assert client.get("/api/catalog/search", params={"q": "a"}).json()["error"]["code"] == "INVALID_PARAM"


def test_files_lists_quantizations_with_sizes(client):
    client.app.state.catalog_transport = hf([])
    r = client.get("/api/catalog/files", params={"repo": "unsloth/gemma-4-E2B-it-GGUF"}).json()
    assert r["vision"] is True and r["license"] == "apache-2.0" and r["default"] == "Q4_K_M"
    assert r["files"] == [
        {"quantization": "Q4_K_M", "size": 300},
        {"quantization": "Q6_K", "size": 400},  # split file: parts add up
        {"quantization": "Q8_0", "size": 500},
    ]
    assert client.get("/api/catalog/files", params={"repo": "a/../b"}).json()["error"]["code"] == "INVALID_MODEL_NAME"
    assert client.get("/api/catalog/files", params={"repo": "x/missing"}).status_code == 404


def test_provider_model_names():
    assert catalog.provider_model("ollama", "Qwen/Qwen3-4B-GGUF", "q4_k_m") == ("hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M", None)
    assert catalog.provider_model("lmstudio", "Qwen/Qwen3-4B-GGUF", "Q8_0") == (
        "https://huggingface.co/Qwen/Qwen3-4B-GGUF",
        "Q8_0",
    )
    for repo, quant in [("Qwen/Qwen3; rm", "Q4_K_M"), ("Qwen/Qwen3-4B-GGUF", "Q4 x")]:
        with pytest.raises(AppError):
            catalog.provider_model("ollama", repo, quant)


@respx.mock
def test_download_goes_to_the_provider(client):
    respx.get(f"{LMS}/api/v1/models").respond(json={"models": []})
    route = respx.post(f"{LMS}/api/v1/models/download").respond(
        json={"job_id": "j1", "status": "completed", "total_size_bytes": 10}
    )
    job = client.post("/api/catalog/download", json={"provider": "lmstudio", "repo": "Qwen/Qwen3-4B-GGUF"}).json()
    assert job["model"] == "https://huggingface.co/Qwen/Qwen3-4B-GGUF"
    for _ in range(50):
        if route.called:
            break
        time.sleep(0.02)
    assert json.loads(route.calls[0].request.content) == {
        "model": "https://huggingface.co/Qwen/Qwen3-4B-GGUF",
        "quantization": "Q4_K_M",
    }

    pull = respx.post(f"{OLLAMA}/api/pull").respond(text=json.dumps({"status": "success"}) + "\n")
    job = client.post(
        "/api/catalog/download", json={"provider": "ollama", "repo": "gpustack/bge-m3-GGUF", "quantization": "Q8_0"}
    ).json()
    assert job["model"] == "hf.co/gpustack/bge-m3-GGUF:Q8_0"
    for _ in range(50):
        if pull.called:
            break
        time.sleep(0.02)
    assert json.loads(pull.calls[0].request.content)["model"] == "hf.co/gpustack/bge-m3-GGUF:Q8_0"
