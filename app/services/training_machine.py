"""Training on this PC (Phase 15, threat-free helpers; SupportTrainning_1.md T7 and suggestions).

- Machine checks before a run: free disk on the AI's drive, mains power or battery, and what
  else holds graphics memory. They become risks in the run's check (training_risks).
- Keep awake: Windows is asked not to sleep while a job runs (SetThreadExecutionState) and is
  told it may again afterwards, also when the job fails.
- Suggested settings: epochs, sequence length, LoRA rank and learning rate from the number of
  conversations, their lengths and the graphics card. Heuristics, and the UI says so.
"""

import json
import logging
import math
import shutil
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DISK_BLOCK_GB = 10  # below this a run is refused: the GGUF export alone needs several GB
DISK_WARN_GB = 30
CHARS_PER_TOKEN = 2.0  # Lao and Thai have no spaces: about 2 characters per token (a rough guide)


def free_gb(folder: Path) -> float | None:
    try:
        probe = folder if folder.exists() else folder.parent
        return shutil.disk_usage(probe).free / 1024**3
    except OSError:
        return None


def on_battery() -> bool:
    try:
        import psutil

        battery = psutil.sensors_battery()
    except Exception:  # noqa: BLE001 - no battery information: a desktop
        return False
    return battery is not None and not battery.power_plugged


def gpu_users(skip: set[int] | None = None) -> list[dict[str, Any]]:
    """Other programs holding graphics memory (name and MB), largest first; [] when unknown."""
    try:
        import psutil
        import pynvml
    except ImportError:
        return []
    out: dict[int, dict[str, Any]] = {}
    try:
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001
        return []
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        procs = []
        for fn in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
            try:
                procs += getattr(pynvml, fn)(handle)
            except Exception:  # noqa: BLE001 - not supported on this driver
                pass
        for p in procs:
            if skip and p.pid in skip:
                continue
            try:
                name = psutil.Process(p.pid).name()
            except Exception:  # noqa: BLE001 - ended or not ours to read
                name = f"pid {p.pid}"
            used = (getattr(p, "usedGpuMemory", None) or 0) // 1024**2
            if p.pid not in out or used > out[p.pid]["mb"]:
                out[p.pid] = {"name": name, "mb": used}
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass
    return sorted(out.values(), key=lambda u: -u["mb"])


def vram_need_gb(params_b: float) -> float:
    """Rough graphics memory a 4-bit QLoRA run of this size needs (weights ~0.7 GB per billion
    parameters with the vision/embedding parts, plus ~1.5 GB for activations and the optimizer at
    short lengths). Only the 0.5B model was measured on 4 GB; the rest is a rule of thumb."""
    return round(0.7 * params_b + 1.5, 1)


def params_from_name(repo: str) -> float | None:
    """The size in a repository name ("gemma-3-4b-it" -> 4.0, "Qwen2.5-0.5B" -> 0.5), if any."""
    import re

    sizes = re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z])", repo.split("/")[-1])
    return float(sizes[-1]) if sizes else None


def model_too_big(params_b: float | None, vram_gb: float | None) -> dict[str, Any] | None:
    """A model that does not fit the card is split onto the CPU, which 4-bit training refuses."""
    if params_b is None or vram_gb is None:
        return None
    need = vram_need_gb(params_b)
    if need <= vram_gb:
        return None
    return {"code": "TOO_BIG_FOR_GPU", "level": "high", "params": {"need_gb": need, "vram_gb": round(vram_gb, 1)}}


def machine_risks(folder: Path) -> list[dict[str, Any]]:
    risks: list[dict[str, Any]] = []
    free = free_gb(folder)
    if free is not None and free < DISK_WARN_GB:
        level = "high" if free < DISK_BLOCK_GB else "warn"
        risks.append(
            {"code": "LOW_DISK", "level": level, "params": {"free_gb": round(free, 1), "need_gb": DISK_WARN_GB}}
        )
    if on_battery():
        risks.append({"code": "ON_BATTERY", "level": "warn", "params": {}})
    users = [u for u in gpu_users() if u["mb"] >= 300]
    if users:
        names = ", ".join(f"{u['name']} ({u['mb']} MB)" for u in users[:4])
        risks.append({"code": "GPU_IN_USE", "level": "warn", "params": {"programs": names}})
    return risks


# --- keep the PC awake while a job runs (Windows) ---------------------------------------------

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake(on: bool) -> bool:
    """Ask Windows not to sleep (on) or to behave normally again (off). The request belongs to the
    calling thread, so the job calls both from the event loop's thread. False when not possible."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except Exception:  # noqa: BLE001
        log.warning("Could not change the sleep setting for training")
        return False


# --- suggested settings ---------------------------------------------------------------------


def conversation_chars(source_dir: Path) -> list[int]:
    """Characters per conversation in the AI's source files (what training will see)."""
    sizes: list[int] = []
    for path in sorted(source_dir.glob("*.jsonl")) if source_dir.is_dir() else []:
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                messages = record.get("messages") if isinstance(record, dict) else None
                if isinstance(messages, list):
                    sizes.append(sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict)))
    return sizes


def suggest(records: int, chars: list[int], vram_gb: float | None) -> dict[str, Any]:
    """Settings that usually suit this much data on this card (QLoRA common practice):
    fewer passes for more data, a sequence length that fits 95% of the conversations without
    wasting memory, a rank that the card can hold."""
    epochs = 3.0 if records < 100 else 2.0 if records < 500 else 1.0
    cap = 1024 if (vram_gb or 0) < 7 else 2048 if (vram_gb or 0) < 13 else 4096
    if chars:
        ordered = sorted(chars)
        p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
        tokens = p95 / CHARS_PER_TOKEN + 32  # the chat template's markers
        length = 256
        while length < tokens and length < cap:
            length *= 2
    else:
        length = 512
    rank = 32 if (vram_gb or 0) >= 12 and records >= 1000 else 16
    return {
        "epochs": epochs,
        "max_seq_length": int(min(length, cap)),
        "lora_r": rank,
        "learning_rate": 2e-4,
        "basis": {
            "records": records,
            "p95_chars": (sorted(chars)[math.ceil(0.95 * len(chars)) - 1] if chars else None),
            "vram_gb": round(vram_gb, 1) if vram_gb else None,
        },  # fmt: skip
    }
