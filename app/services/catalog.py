"""Model catalog for the Models page: recommended models per provider and, when the user
presses Search, a Hugging Face search of GGUF models.

- Ollama: names from the official library (ollama.com/library), pulled as they are; models that
  are only on Hugging Face are pulled as "hf.co/<repo>:<quantization>".
- LM Studio: GGUF repositories on Hugging Face, downloaded with
  POST /api/v1/models/download {"model": "https://huggingface.co/<repo>", "quantization"}.

Both lists were checked on 2026-10-08: Ollama names and sizes against registry.ollama.ai, the
Hugging Face repositories (Q4_K_M file size, license) against the Hugging Face API. Searching
sends only the search words to huggingface.co, and only when the user presses Search.
"""

import re

import httpx

from ..errors import AppError

HF_API = "https://huggingface.co/api/models"
TIMEOUT = httpx.Timeout(10.0)
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
QUANT = re.compile(r"(IQ\d_[A-Z]+|Q\d_K(?:_[SML])?|Q\d_\d|Q\d|F16|BF16|F32|MXFP4)", re.IGNORECASE)
DEFAULT_QUANT = "Q4_K_M"

# kind: chat | embedding. tags: tools, vision, th (strong Thai), sea (Southeast Asian incl. Lao),
# multilingual, small, code (made for writing code). Sizes are the Q4_K_M file (vision models also
# need a small mmproj file); `quant`: the file type when a repository has no Q4_K_M.
# The coder models were checked on Hugging Face and Ollama on 2026-10-24.
LMSTUDIO = [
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
    {"repo": "lmstudio-community/Qwen2.5-Coder-3B-Instruct-GGUF", "name": "Qwen2.5 Coder 3B", "kind": "chat",
     "size": 1_929_903_072, "license": None, "tags": ["code"]},
    {"repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "name": "Qwen2.5 Coder 7B", "kind": "chat",
     "size": 4_683_073_536, "license": "apache-2.0", "tags": ["code", "large"]},
    # more, checked on Hugging Face on 2026-10-24 (size of the file that is downloaded)
    {"repo": "Qwen/Qwen3-8B-GGUF", "name": "Qwen3 8B", "kind": "chat", "size": 5_027_783_488,
     "license": "apache-2.0", "tags": ["tools", "multilingual", "large"]},
    {"repo": "Qwen/Qwen3-14B-GGUF", "name": "Qwen3 14B", "kind": "chat", "size": 9_001_752_960,
     "license": "apache-2.0", "tags": ["tools", "multilingual", "large"]},
    {"repo": "lmstudio-community/gemma-3-12b-it-GGUF", "name": "Gemma 3 12B", "kind": "chat", "size": 7_300_574_976,
     "license": "gemma", "tags": ["vision", "multilingual", "large"]},
    {"repo": "scb10x/typhoon2.1-gemma3-12b-gguf", "name": "Typhoon 2.1 (Gemma 3 12B)", "kind": "chat",
     "size": 7_300_582_912, "license": "gemma", "tags": ["th", "large"]},
    {"repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "name": "Llama 3.1 8B", "kind": "chat",
     "size": 4_920_739_232, "license": "llama3.1", "tags": ["tools", "multilingual", "large"]},
    {"repo": "lmstudio-community/gpt-oss-20b-GGUF", "name": "gpt-oss 20B", "kind": "chat", "size": 12_109_565_632,
     "license": "apache-2.0", "tags": ["tools", "large"], "quant": "MXFP4"},
    {"repo": "lmstudio-community/Mistral-Small-3.2-24B-Instruct-2506-GGUF", "name": "Mistral Small 3.2 24B",
     "kind": "chat", "size": 14_333_909_728, "license": "apache-2.0",
     "tags": ["tools", "vision", "multilingual", "large"]},
    {"repo": "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF", "name": "Qwen2.5-VL 3B", "kind": "chat", "size": 1_929_901_056,
     "license": "apache-2.0", "tags": ["vision"]},
    {"repo": "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF", "name": "Qwen2.5-VL 7B", "kind": "chat", "size": 4_683_072_032,
     "license": "apache-2.0", "tags": ["vision", "large"]},
    {"repo": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF", "name": "Qwen2.5 Coder 1.5B", "kind": "chat",
     "size": 1_117_320_768, "license": "apache-2.0", "tags": ["code", "small"]},
    {"repo": "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", "name": "Qwen2.5 Coder 14B", "kind": "chat",
     "size": 8_988_110_272, "license": "apache-2.0", "tags": ["code", "large"]},
    {"repo": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "name": "Qwen3 Coder 30B-A3B", "kind": "chat",
     "size": 18_556_689_568, "license": "apache-2.0", "tags": ["code", "tools", "large"]},
    {"repo": "Qwen/Qwen3-0.6B-GGUF", "name": "Qwen3 0.6B", "kind": "chat", "size": 639_446_688,
     "license": "apache-2.0", "tags": ["small", "multilingual"], "quant": "Q8_0"},
    {"repo": "lmstudio-community/gemma-3-1b-it-GGUF", "name": "Gemma 3 1B", "kind": "chat", "size": 806_058_240,
     "license": "gemma", "tags": ["small", "multilingual"]},
    {"repo": "bartowski/Llama-3.2-1B-Instruct-GGUF", "name": "Llama 3.2 1B", "kind": "chat", "size": 807_694_464,
     "license": "llama3.2", "tags": ["small"]},
    {"repo": "Qwen/Qwen3-Embedding-0.6B-GGUF", "name": "Qwen3 Embedding 0.6B", "kind": "embedding",
     "size": 639_150_592, "license": "apache-2.0", "tags": ["multilingual"], "quant": "Q8_0"},
    {"repo": "gpustack/bge-m3-GGUF", "name": "BGE-M3", "kind": "embedding", "size": 437_778_496,
     "license": "mit", "tags": ["multilingual"]},
    {"repo": "nomic-ai/nomic-embed-text-v1.5-GGUF", "name": "Nomic Embed Text v1.5", "kind": "embedding",
     "size": 84_106_624, "license": "apache-2.0", "tags": []},
]  # fmt: skip

# Ollama: `model` is what is pulled. Sizes are the whole download (model + projector + template).
OLLAMA = [
    {"model": "qwen3:4b", "name": "Qwen3 4B", "kind": "chat", "size": 2_497_293_444,
     "license": "apache-2.0", "tags": ["tools", "multilingual"]},
    {"model": "gemma4:e2b", "name": "Gemma 4 E2B", "kind": "chat", "size": 4_587_156_264,
     "license": "apache-2.0", "tags": ["tools", "vision", "multilingual"]},
    {"model": "gemma3:4b", "name": "Gemma 3 4B", "kind": "chat", "size": 3_338_801_315,
     "license": "gemma", "tags": ["vision", "multilingual"]},
    {"model": "hf.co/scb10x/typhoon2.1-gemma3-4b-gguf:Q4_K_M", "name": "Typhoon 2.1 (Gemma 3 4B)", "kind": "chat",
     "size": 2_489_764_704, "license": "gemma", "tags": ["th"]},
    {"model": "hf.co/aisingapore/Llama-SEA-LION-v3.5-8B-R-GGUF:Q4_K_M", "name": "SEA-LION v3.5 8B", "kind": "chat",
     "size": 4_920_735_840, "license": "llama3.1", "tags": ["sea", "large"]},
    {"model": "granite4:micro", "name": "Granite 4.0 Micro", "kind": "chat", "size": 2_099_520_968,
     "license": "apache-2.0", "tags": ["tools"]},
    {"model": "llama3.2:3b", "name": "Llama 3.2 3B", "kind": "chat", "size": 2_019_392_628,
     "license": "llama3.2", "tags": ["tools"]},
    {"model": "phi4-mini:3.8b", "name": "Phi-4 mini", "kind": "chat", "size": 2_491_876_363,
     "license": None, "tags": []},
    {"model": "qwen3:1.7b", "name": "Qwen3 1.7B", "kind": "chat", "size": 1_359_292_957,
     "license": "apache-2.0", "tags": ["small", "multilingual"]},
    {"model": "qwen2.5-coder:3b", "name": "Qwen2.5 Coder 3B", "kind": "chat", "size": 1_929_912_626,
     "license": None, "tags": ["code"]},
    {"model": "qwen2.5-coder:7b", "name": "Qwen2.5 Coder 7B", "kind": "chat", "size": 4_683_087_561,
     "license": "apache-2.0", "tags": ["code", "large"]},
    # more, checked in the Ollama library on 2026-10-24 (the whole download)
    {"model": "qwen3:8b", "name": "Qwen3 8B", "kind": "chat", "size": 5_225_388_164,
     "license": "apache-2.0", "tags": ["tools", "multilingual", "large"]},
    {"model": "qwen3:14b", "name": "Qwen3 14B", "kind": "chat", "size": 9_276_198_565,
     "license": "apache-2.0", "tags": ["tools", "multilingual", "large"]},
    {"model": "gemma3:12b", "name": "Gemma 3 12B", "kind": "chat", "size": 8_164_039_732,
     "license": "gemma", "tags": ["vision", "multilingual", "large"]},
    {"model": "hf.co/scb10x/typhoon2.1-gemma3-12b-gguf:Q4_K_M", "name": "Typhoon 2.1 (Gemma 3 12B)", "kind": "chat",
     "size": 7_300_582_912, "license": "gemma", "tags": ["th", "large"]},
    {"model": "llama3.1:8b", "name": "Llama 3.1 8B", "kind": "chat", "size": 4_920_753_328,
     "license": "llama3.1", "tags": ["tools", "multilingual", "large"]},
    {"model": "gpt-oss:20b", "name": "gpt-oss 20B", "kind": "chat", "size": 13_793_441_566,
     "license": "apache-2.0", "tags": ["tools", "large"]},
    {"model": "mistral-small3.2:24b", "name": "Mistral Small 3.2 24B", "kind": "chat", "size": 15_177_384_862,
     "license": "apache-2.0", "tags": ["tools", "vision", "multilingual", "large"]},
    {"model": "qwen2.5vl:3b", "name": "Qwen2.5-VL 3B", "kind": "chat", "size": 3_200_627_168,
     "license": "apache-2.0", "tags": ["vision"]},
    {"model": "qwen2.5vl:7b", "name": "Qwen2.5-VL 7B", "kind": "chat", "size": 5_969_245_856,
     "license": "apache-2.0", "tags": ["vision", "large"]},
    {"model": "qwen2.5-coder:1.5b", "name": "Qwen2.5 Coder 1.5B", "kind": "chat", "size": 986_062_089,
     "license": "apache-2.0", "tags": ["code", "small"]},
    {"model": "qwen2.5-coder:14b", "name": "Qwen2.5 Coder 14B", "kind": "chat", "size": 8_988_124_298,
     "license": "apache-2.0", "tags": ["code", "large"]},
    {"model": "qwen3-coder:30b", "name": "Qwen3 Coder 30B-A3B", "kind": "chat", "size": 18_556_700_761,
     "license": "apache-2.0", "tags": ["code", "tools", "large"]},
    {"model": "qwen3:0.6b", "name": "Qwen3 0.6B", "kind": "chat", "size": 522_653_767,
     "license": "apache-2.0", "tags": ["small", "multilingual"]},
    {"model": "gemma3:1b", "name": "Gemma 3 1B", "kind": "chat", "size": 806_067_407,
     "license": "gemma", "tags": ["small", "multilingual"]},
    {"model": "llama3.2:1b", "name": "Llama 3.2 1B", "kind": "chat", "size": 1_321_098_329,
     "license": "llama3.2", "tags": ["small"]},
    {"model": "qwen3-embedding:0.6b", "name": "Qwen3 Embedding 0.6B", "kind": "embedding", "size": 639_150_858,
     "license": "apache-2.0", "tags": ["multilingual"]},
    {"model": "mxbai-embed-large", "name": "mxbai Embed Large", "kind": "embedding", "size": 669_615_493,
     "license": "apache-2.0", "tags": []},
    {"model": "bge-m3", "name": "BGE-M3", "kind": "embedding", "size": 1_157_672_268,
     "license": "mit", "tags": ["multilingual"]},
    {"model": "nomic-embed-text", "name": "Nomic Embed Text", "kind": "embedding", "size": 274_302_030,
     "license": "apache-2.0", "tags": []},
]  # fmt: skip

RECOMMENDED = {"ollama": OLLAMA, "lmstudio": LMSTUDIO}


def _norm(name: str) -> str:
    """A comparable name: lower case, no namespace, no -GGUF / -it / -instruct / :latest."""
    n = name.lower().rsplit("/", 1)[-1].removesuffix(":latest")
    for suffix in ("-gguf", "-instruct", "-it"):
        n = n.removesuffix(suffix)
    return n.replace("_", "-")


def mark_installed(provider: str, entries: list[dict], installed: list[str]) -> list[dict]:
    """Best effort: an entry counts as installed when a model with the same name is present."""
    have = {_norm(n) for n in installed} | {n.lower() for n in installed}
    out = []
    for e in entries:
        key = e.get("model") or e.get("repo") or ""
        want = _norm(key)
        # LM Studio may add a prefix to the name (e.g. "text-embedding-nomic-embed-text-v1.5").
        hit = key.lower() in have or want in have or any(h.endswith("-" + want) for h in have)
        out.append({**e, "installed": hit})
    return out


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
