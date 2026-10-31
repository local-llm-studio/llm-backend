"""Shared helpers: JSON-line events on stdout (the app reads them later), hashing, paths that
cannot leave the AI's folder, and the AI's manifest."""

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, NoReturn

MANIFEST = "ai.json"


def emit(kind: str, **fields: Any) -> None:
    """One JSON object per line, e.g. {"type": "log", "step": 10, "loss": 1.2}. Humans can read
    it, and the app's job monitor parses it."""
    print(json.dumps({"type": kind, "time": round(time.time(), 3), **fields}, ensure_ascii=False), flush=True)


def fail(code: str, **params: Any) -> NoReturn:
    emit("error", code=code, **params)
    sys.exit(2)


def native_bf16(capability: tuple[int, int] | list[int] | None) -> bool:
    """bf16 runs natively from compute capability 8.0 (Ampere). torch.cuda.is_bf16_supported()
    can say True on older cards because it counts emulation, which is slow or unstable: on a
    compute capability 7.x card training must use fp16."""
    return bool(capability) and tuple(capability)[0] >= 8


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def inside(base: Path, relative: str | Path) -> Path:
    """`base / relative`, refused if it leaves `base` (no '..', no absolute paths)."""
    path = (base / relative).resolve()
    try:
        path.relative_to(base.resolve())
    except ValueError:
        fail("PATH_OUTSIDE_AI_FOLDER", path=str(relative))
    return path


def load_ai(folder: Path) -> dict[str, Any]:
    """The AI folder must hold the ai.json the app wrote; scripts never run anything from it."""
    try:
        data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        fail("NOT_AN_AI_FOLDER", folder=str(folder))
    if data.get("format") != "local-llm-studio.ai/1" or not data.get("id"):
        fail("NOT_AN_AI_FOLDER", folder=str(folder))
    return data


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# Chat markers of the model families the app knows (the same as app/services/training_catalog.py
# TEMPLATES; a test keeps them equal). Used to learn only the answers.
RESPONSE_MARKERS: dict[str, dict[str, str]] = {
    "chatml": {"instruction_part": "<|im_start|>user\n", "response_part": "<|im_start|>assistant\n"},
    "llama3": {
        "instruction_part": "<|start_header_id|>user<|end_header_id|>\n\n",
        "response_part": "<|start_header_id|>assistant<|end_header_id|>\n\n",
    },
    "gemma": {"instruction_part": "<start_of_turn>user\n", "response_part": "<start_of_turn>model\n"},
}


def detect_response_markers(rendered: str) -> tuple[str, dict[str, str]] | None:
    """The family whose user and answer markers both appear in a conversation rendered with the
    model's own chat template, or None (then the whole text is learned, as before)."""
    for family, parts in RESPONSE_MARKERS.items():
        if parts["instruction_part"] in rendered and parts["response_part"] in rendered:
            return family, dict(parts)
    return None


class Watchdog:
    """Stops a run that has gone wrong, from its logged numbers: a loss that is not a number (the
    weights are broken from here on), a gradient norm that stays not a number, or one far above
    its usual size (the update jumped; what follows is usually lost). The app watches the graphics
    card's memory and heat.

    One gradient norm that is inf or NaN is normal with fp16 (cards without bf16, e.g. a GTX
    1650): the loss scaler finds the overflow, skips that update and lowers its scale. Only a few
    in a row mean the run is not learning any more."""

    SPIKE = 10.0  # times the median gradient norm so far
    WARM = 10  # logged steps before spikes are judged (the first ones are large anyway)
    BAD_NORMS = 3  # gradient norms in a row that are not a number

    def __init__(self) -> None:
        self.norms: list[float] = []
        self.bad = 0  # gradient norms in a row that are not a number

    def check(self, logs: dict[str, Any] | None) -> tuple[str, float] | None:
        import math

        logs = logs or {}
        loss = logs.get("loss")
        if isinstance(loss, (int, float)) and not math.isfinite(loss):
            return "nan_loss", float(loss)
        norm = logs.get("grad_norm")
        if not isinstance(norm, (int, float)):
            return None
        if not math.isfinite(norm):
            self.bad += 1  # a skipped fp16 update; stop only when it keeps happening
            return ("nan_loss", float(norm)) if self.bad >= self.BAD_NORMS else None
        self.bad = 0
        if len(self.norms) >= self.WARM:
            usual = sorted(self.norms)[len(self.norms) // 2]
            if usual > 0 and norm > self.SPIKE * usual:
                return "grad_spike", round(float(norm), 4)
        self.norms.append(float(norm))
        return None
