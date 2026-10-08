"""Base models offered for training (My AI > Train). Each was checked to exist on Hugging Face
(2026-10-09) with the license tag shown; the user still reads the license before downloading.

`template` picks the chat markers so only the answers are learned (train_on_responses_only);
None trains on the whole text. `params_b` is the size in billions of parameters; on 4 GB VRAM
only the 0.5B model was measured (docs/TRAINING_EXPERIMENT.md), the rest is a rough guide.
"""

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
