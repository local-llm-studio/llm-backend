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
    GTX 16xx / RTX 20xx (7.5) training must use fp16."""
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
