"""Base models offered for training (My AI > Train). Each was checked to exist on Hugging Face
(2026-10-09) with the license tag shown; the user still reads the license before downloading.

`template` picks the chat markers so only the answers are learned (train_on_responses_only);
None trains on the whole text. `params_b` is the size in billions of parameters; on 4 GB VRAM
only the 0.5B model was measured (docs/TRAINING_EXPERIMENT.md), the rest is a rough guide.
"""

import json
import os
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
