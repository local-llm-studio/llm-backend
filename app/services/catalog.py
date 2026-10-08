"""Model catalog for the Models page: a short list of recommended models and, when the user
presses Search, a Hugging Face search of GGUF models.

Every entry is a GGUF repository on Hugging Face, so both providers can download it:
- LM Studio: POST /api/v1/models/download {"model": "https://huggingface.co/<repo>", "quantization"}
- Ollama:    pull "hf.co/<repo>:<quantization>"

The recommended list was checked on 2026-10-08 against the Hugging Face API (repository exists,
Q4_K_M file size, license). Searching sends only the search words to huggingface.co, and only
when the user presses Search; nothing else about the user or the PC is sent.
"""

import re

import httpx

from ..errors import AppError

HF_API = "https://huggingface.co/api/models"
TIMEOUT = httpx.Timeout(10.0)
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
QUANT = re.compile(r"(IQ\d_[A-Z]+|Q\d_K(?:_[SML])?|Q\d_\d|Q\d|F16|BF16|F32)", re.IGNORECASE)
DEFAULT_QUANT = "Q4_K_M"

# kind: chat | embedding. tags: tools, vision, th (strong Thai), sea (Southeast Asian incl. Lao),
# multilingual, small. Sizes are the Q4_K_M file (vision models also need a small mmproj file).
RECOMMENDED = [
    {"repo": "Qwen/Qwen3-4B-GGUF", "name": "Qwen3 4B", "kind": "chat", "size": 2_497_280_256,
     "license": "apache-2.0", "tags": ["tools", "multilingual"]},
    {"repo": "unsloth/gemma-4-E2B-it-GGUF", "name": "Gemma 4 E2B", "kind": "chat", "size": 3_106_738_272,
     "license": "apache-2.0", "tags": ["tools", "vision", "multilingual"]},
    {"repo": "lmstudio-community/gemma-3-4b-it-GGUF", "name": "Gemma 3 4B", "kind": "chat", "size": 2_489_757_856,
     "license": "gemma", "tags": ["vision", "multilingual"]},
    {"repo": "scb10x/typhoon2.1-gemma3-4b-gguf", "name": "Typhoon 2.1 (Gemma 3 4B)", "kind": "chat",
     "size": 2_489_764_704, "license": "gemma", "tags": ["th"]},
    {"repo": "aisingapore/Llama-SEA-LION-v3.5-8B-R-GGUF", "name": "SEA-LION v3.5 8B", "kind": "chat",
     "size": 4_920_735_840, "license": "llama3.1", "tags": ["sea", "large"]},
    {"repo": "ibm-granite/granite-4.0-micro-GGUF", "name": "Granite 4.0 Micro", "kind": "chat", "size": 2_099_502_528,
     "license": "apache-2.0", "tags": ["tools"]},
    {"repo": "bartowski/Llama-3.2-3B-Instruct-GGUF", "name": "Llama 3.2 3B", "kind": "chat", "size": 2_019_377_696,
     "license": "llama3.2", "tags": ["tools"]},
    {"repo": "lmstudio-community/Phi-4-mini-instruct-GGUF", "name": "Phi-4 mini", "kind": "chat",
     "size": 2_491_874_400, "license": None, "tags": []},
    {"repo": "lmstudio-community/Qwen3-1.7B-GGUF", "name": "Qwen3 1.7B", "kind": "chat", "size": 1_282_439_328,
     "license": None, "tags": ["small", "multilingual"]},
    {"repo": "gpustack/bge-m3-GGUF", "name": "BGE-M3", "kind": "embedding", "size": 437_778_496,
     "license": "mit", "tags": ["multilingual"]},
    {"repo": "nomic-ai/nomic-embed-text-v1.5-GGUF", "name": "Nomic Embed Text v1.5", "kind": "embedding",
     "size": 84_106_624, "license": "apache-2.0", "tags": []},
]  # fmt: skip


def check_repo(repo: str) -> str:
    repo = repo.strip()
    if not REPO.match(repo) or ".." in repo:
        raise AppError("INVALID_MODEL_NAME")
    return repo


def check_quant(q: str) -> str:
    q = q.strip().upper()
    if not QUANT.fullmatch(q):
        raise AppError("INVALID_MODEL_NAME")
    return q


def provider_model(provider: str, repo: str, quant: str) -> tuple[str, str | None]:
    """(model, quantization) to give the provider's download for this repo."""
    repo, quant = check_repo(repo), check_quant(quant)
    if provider == "ollama":
        return f"hf.co/{repo}:{quant}", None
    return f"https://huggingface.co/{repo}", quant


def _get(url: str, params: dict | None, transport: httpx.BaseTransport | None):
    try:
        with httpx.Client(timeout=TIMEOUT, transport=transport, follow_redirects=False) as c:
            r = c.get(url, params=params, headers={"Accept": "application/json"})
    except httpx.HTTPError as e:
        raise AppError("CATALOG_FAILED", 502, detail=str(e)[:200]) from e
    if r.status_code == 404:
        raise AppError("MODEL_NOT_FOUND", 404, provider="huggingface", model=url.rsplit("/models/", 1)[-1][:200])
    if r.status_code != 200:
        raise AppError("CATALOG_FAILED", 502, detail=f"HTTP {r.status_code}")
    return r.json()


def search(q: str, transport: httpx.BaseTransport | None = None) -> list[dict]:
    q = " ".join(q.split())[:100]
    if len(q) < 2:
        raise AppError("INVALID_PARAM", key="q")
    params = {"search": q, "filter": "gguf", "sort": "downloads", "direction": "-1", "limit": "30"}
    data = _get(HF_API, params, transport)
    out = []
    for m in data if isinstance(data, list) else []:
        repo = m.get("id") or m.get("modelId") or ""
        if not REPO.match(repo):
            continue
        tags = m.get("tags") or []
        out.append(
            {
                "repo": repo,
                "downloads": m.get("downloads"),
                "likes": m.get("likes"),
                "kind": "embedding"
                if m.get("pipeline_tag") in ("feature-extraction", "sentence-similarity")
                else "chat",
                "license": next(
                    (t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")), None
                ),
            }
        )
    return out


def files(repo: str, transport: httpx.BaseTransport | None = None) -> dict:
    """The GGUF files of a repository with their quantization and size (the user picks one)."""
    repo = check_repo(repo)
    data = _get(f"{HF_API}/{repo}", {"blobs": "true"}, transport)
    quants: dict[str, int] = {}
    vision = False
    for s in data.get("siblings") or []:
        name = str(s.get("rfilename") or "")
        if not name.lower().endswith(".gguf"):
            continue
        if "mmproj" in name.lower():
            vision = True
            continue
        m = QUANT.search(name.rsplit("/", 1)[-1])
        if m:
            q = m.group(1).upper()
            quants[q] = quants.get(q, 0) + int(s.get("size") or 0)  # split files add up
    card = data.get("cardData") or {}
    return {
        "repo": repo,
        "license": card.get("license") if isinstance(card, dict) else None,
        "vision": vision,
        "files": [{"quantization": q, "size": size} for q, size in sorted(quants.items(), key=lambda kv: kv[1])],
        "default": DEFAULT_QUANT if DEFAULT_QUANT in quants else (next(iter(quants), None)),
    }
