"""Base models offered for training (My AI > Train). Each was checked to exist on Hugging Face
(2026-10-09) with the license tag shown; the user still reads the license before downloading.

`template` picks the chat markers so only the answers are learned (train_on_responses_only);
None trains on the whole text. `params_b` is the size in billions of parameters; on 4 GB VRAM
only the 0.5B model was measured (docs/TRAINING_EXPERIMENT.md), the rest is a rough guide.
"""

import json
import os
import re
from pathlib import Path
from typing import Any

TEMPLATES: dict[str, dict[str, str]] = {
    # Qwen 2.5 / 3: ChatML
    "chatml": {"instruction_part": "<|im_start|>user\n", "response_part": "<|im_start|>assistant\n"},
    "llama3": {
        "instruction_part": "<|start_header_id|>user<|end_header_id|>\n\n",
        "response_part": "<|start_header_id|>assistant<|end_header_id|>\n\n",
    },
    "gemma": {"instruction_part": "<start_of_turn>user\n", "response_part": "<start_of_turn>model\n"},
}

BASE_MODELS: list[dict[str, Any]] = [
    {
        "repo": "unsloth/Qwen2.5-0.5B-Instruct",
        "params_b": 0.5,
        "license": "apache-2.0",
        "template": "chatml",
        "note": "measured",
    },
    {"repo": "unsloth/Qwen3-0.6B", "params_b": 0.6, "license": "apache-2.0", "template": "chatml", "note": None},
    {
        "repo": "unsloth/Llama-3.2-1B-Instruct",
        "params_b": 1.0,
        "license": "llama3.2",
        "template": "llama3",
        "note": None,
    },
    {"repo": "unsloth/gemma-3-1b-it", "params_b": 1.0, "license": "gemma", "template": "gemma", "note": None},
    {
        "repo": "unsloth/Qwen2.5-1.5B-Instruct",
        "params_b": 1.5,
        "license": "apache-2.0",
        "template": "chatml",
        "note": None,
    },
    {"repo": "unsloth/Qwen3-1.7B", "params_b": 1.7, "license": "apache-2.0", "template": "chatml", "note": None},
    {
        "repo": "unsloth/Llama-3.2-3B-Instruct",
        "params_b": 3.0,
        "license": "llama3.2",
        "template": "llama3",
        "note": None,
    },
    {"repo": "unsloth/Phi-4-mini-instruct", "params_b": 3.8, "license": "mit", "template": None, "note": None},
    {"repo": "unsloth/Qwen3-4B", "params_b": 4.0, "license": "apache-2.0", "template": "chatml", "note": None},
    {
        "repo": "typhoon-ai/typhoon2.1-gemma3-4b",
        "params_b": 4.0,
        "license": "gemma",
        "template": "gemma",
        "note": "thai_untested",
    },
]


def find(repo: str) -> dict[str, Any] | None:
    return next((m for m in BASE_MODELS if m["repo"] == repo), None)


def responses_only(repo: str) -> dict[str, str] | None:
    model = find(repo)
    return TEMPLATES.get(model["template"]) if model and model["template"] else None


# --- What is already downloaded (the Hugging Face cache on this PC) ------------------------

# Unsloth downloads a 4-bit copy next to the repository it was asked for; both count for it.
QUANT_SUFFIXES = ("-unsloth-bnb-4bit", "-bnb-4bit")
# chat models only; speech models (Whisper, MMS-TTS) are in the same cache
_NOT_TEXT = ("Whisper", "Speech", "Vits", "Wav2Vec")


def hub_cache() -> Path:
    """Where huggingface_hub keeps downloads (the same rules as the library)."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _is_chat_model(snapshot: Path) -> bool:
    try:
        archs = json.loads((snapshot / "config.json").read_text(encoding="utf-8")).get("architectures") or []
    except (OSError, ValueError):
        return False
    return any(
        (a.endswith("ForCausalLM") or a.endswith("ForConditionalGeneration")) and not any(n in a for n in _NOT_TEXT)
        for a in archs
    )


def downloaded(hub: Path | None = None) -> dict[str, int]:
    """Chat models with weights in the cache, by repository, with their size on disk (bytes).
    Read only; nothing is downloaded or changed."""
    hub = hub or hub_cache()
    out: dict[str, int] = {}
    for d in sorted(hub.glob("models--*--*")) if hub.is_dir() else []:
        repo = d.name.removeprefix("models--").replace("--", "/", 1)
        snapshots = [s for s in (d / "snapshots").glob("*") if s.is_dir()]
        if not any(_is_chat_model(s) for s in snapshots):
            continue
        if not any(p.suffix in (".safetensors", ".bin") for s in snapshots for p in s.iterdir()):
            continue
        files = (d / "blobs").glob("*") if (d / "blobs").is_dir() else (p for s in snapshots for p in s.rglob("*"))
        size = sum(f.stat().st_size for f in files if f.is_file())
        for suffix in QUANT_SUFFIXES:
            if repo.endswith(suffix):
                repo = repo.removesuffix(suffix)
                break
        out[repo] = out.get(repo, 0) + size
    return out


# --- Originals of the GGUF models downloaded for chat ---------------------------------------
# A GGUF file is for running a model, not for training it. LM Studio keeps downloads as
# <folder>/<publisher>/<repo>/<file>.gguf, so the folder names are the Hugging Face repository;
# its model card names the model it was made from ("base_model"), which can be trained when it
# has safetensors weights. Looked up only when the user asks (network); the answer is kept.

ORIGINALS_FILE = "training-originals.json"
HF_API = "https://huggingface.co/api/models/"
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
MAX_LOOKUPS = 30
_SKIP = {"my-ai", "blobs", "manifests", "manifests-v2", ".locks"}


def lmstudio_ggufs(root: Path) -> list[str]:
    """Repositories with a .gguf file in LM Studio's folder (the user's own My AI folder skipped)."""
    out = []
    for publisher in sorted(root.iterdir()) if root.is_dir() else []:
        if not publisher.is_dir() or publisher.name in _SKIP:
            continue
        for repo in sorted(publisher.iterdir()):
            name = f"{publisher.name}/{repo.name}"
            if repo.is_dir() and _REPO.fullmatch(name) and any(repo.glob("*.gguf")):
                out.append(name)
    return out


def _base_of(card: dict[str, Any]) -> str | None:
    base = card.get("base_model")
    if isinstance(base, list):
        base = next((b for b in base if isinstance(b, str)), None)
    return base if isinstance(base, str) and _REPO.fullmatch(base) else None


def describe_original(info: dict[str, Any]) -> dict[str, Any]:
    """What a repository offers for training, from the Hugging Face API's model info."""
    files = [s for s in info.get("siblings", []) if isinstance(s, dict)]
    weights = [s for s in files if str(s.get("rfilename", "")).endswith(".safetensors")]
    archs = (info.get("config") or {}).get("architectures") or []
    card = info.get("cardData") or {}
    return {
        "repo": info.get("id"),
        "license": card.get("license") if isinstance(card.get("license"), str) else None,
        "architectures": [a for a in archs if isinstance(a, str)][:3],
        "weights_bytes": sum(int(s.get("size") or 0) for s in weights),
        "has_weights": bool(weights),
        "chat_model": any(a.endswith(("ForCausalLM", "ForConditionalGeneration")) for a in archs if isinstance(a, str)),
        "gated": bool(info.get("gated")),
    }


def find_originals(ggufs: list[str], fetch) -> list[dict[str, Any]]:  # noqa: ANN001
    """For each GGUF repository, its original (if any). `fetch(repo)` returns the API's model
    info dict or None."""
    out = []
    for gguf in ggufs[:MAX_LOOKUPS]:
        info = fetch(gguf)
        if info is None:
            out.append({"gguf": gguf, "status": "lookup_failed"})
            continue
        base = _base_of(info.get("cardData") or {})
        if base is None:
            out.append({"gguf": gguf, "status": "no_base_model"})
            continue
        original = fetch(base)
        if original is None:
            out.append({"gguf": gguf, "original": base, "status": "lookup_failed"})
            continue
        d = describe_original(original)
        status = (
            "trainable"
            if d["has_weights"] and d["chat_model"]
            else "no_weights"
            if not d["has_weights"]
            else "not_chat"
        )
        out.append({"gguf": gguf, "original": base, "status": status, **{k: v for k, v in d.items() if k != "repo"}})
    return out


def hf_fetch(repo: str) -> dict[str, Any] | None:
    import httpx

    if not _REPO.fullmatch(repo):
        return None
    try:
        r = httpx.get(HF_API + repo, params={"blobs": "true"}, timeout=20.0, follow_redirects=False)
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        data = r.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def load_originals(data_dir: Path) -> dict[str, Any]:
    try:
        return json.loads((data_dir / ORIGINALS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"checked_at": None, "items": []}


def save_originals(data_dir: Path, items: list[dict[str, Any]], checked_at: str) -> dict[str, Any]:
    data = {"checked_at": checked_at, "items": items}
    tmp = data_dir / (ORIGINALS_FILE + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(data_dir / ORIGINALS_FILE)
    return data
