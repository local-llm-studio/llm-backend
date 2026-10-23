"""CPU, RAM, NVIDIA GPU and disk information for GET /api/system.

Every reading is {"status": "ok", ...values} or {"status": "unavailable", "reason": CODE}.
A value that cannot be read is never reported as 0 or guessed.
"""

import json
import logging
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import psutil

log = logging.getLogger(__name__)

CACHE_SECONDS = 2.0


def unavailable(reason: str) -> dict:
    return {"status": "unavailable", "reason": reason}


def _cpu_name() -> str | None:
    if sys.platform != "win32":
        return None
    import winreg

    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except OSError:
        return None


def cpu_info() -> dict:
    try:
        return {
            "status": "ok",
            "name": _cpu_name(),
            "cores": psutil.cpu_count(logical=False),
            "threads": psutil.cpu_count(logical=True),
            "usage_percent": psutil.cpu_percent(interval=None),
        }
    except Exception as e:  # psutil can fail in restricted environments
        log.warning("CPU info unavailable: %s", e)
        return unavailable("READ_FAILED")


def ram_info() -> dict:
    try:
        vm = psutil.virtual_memory()
        return {"status": "ok", "total_bytes": vm.total, "used_bytes": vm.total - vm.available}
    except Exception as e:
        log.warning("RAM info unavailable: %s", e)
        return unavailable("READ_FAILED")


def gpu_capability() -> tuple[int, int] | None:
    """CUDA compute capability of the first NVIDIA GPU (e.g. (12, 0) for RTX 50), via NVML."""
    try:
        import pynvml

        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() < 1:
            return None
        major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(pynvml.nvmlDeviceGetHandleByIndex(0))
        return int(major), int(minor)
    except Exception:  # noqa: BLE001 - no NVIDIA GPU, no NVML, or an old driver
        return None


def gpu_info() -> dict:
    """First NVIDIA GPU through NVML (nvidia-ml-py). Non-NVIDIA GPUs are not read."""
    try:
        import pynvml
    except ImportError:
        return unavailable("NVML_MISSING")
    try:
        pynvml.nvmlInit()
    except Exception:
        return unavailable("NO_NVIDIA_GPU")
    try:
        if pynvml.nvmlDeviceGetCount() < 1:
            return unavailable("NO_NVIDIA_GPU")
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        info = {
            "status": "ok",
            "name": name.decode() if isinstance(name, bytes) else name,
            "vram_total_bytes": int(mem.total),
            "vram_used_bytes": int(mem.used),
            "utilization_percent": None,
            "temperature_c": None,
        }
        # Some GPUs/drivers do not report these; leave them None rather than invent a value.
        try:
            info["utilization_percent"] = int(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
        except Exception:
            pass
        try:
            info["temperature_c"] = int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:
            pass
        return info
    except Exception as e:
        log.warning("NVML read failed: %s", e)
        return unavailable("NVML_ERROR")
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def free_vram_bytes() -> int | None:
    gpu = gpu_info()
    if gpu["status"] != "ok":
        return None
    return gpu["vram_total_bytes"] - gpu["vram_used_bytes"]


def _user_env(name: str) -> str | None:
    """A Windows user environment variable as saved now (read-only). A variable set after this
    process started is not in os.environ, but Ollama started later does use it."""
    if sys.platform != "win32":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
        return os.path.expandvars(str(value)) or None
    except OSError:
        return None


def _lmstudio_folder() -> Path:
    """LM Studio's download folder: "downloadsFolder" in ~/.lmstudio/settings.json (changed in
    LM Studio under My Models), else the default ~/.lmstudio/models."""
    home = Path.home() / ".lmstudio"
    try:
        folder = json.loads((home / "settings.json").read_text(encoding="utf-8")).get("downloadsFolder")
        if isinstance(folder, str) and folder.strip():
            return Path(folder)
    except (OSError, ValueError):
        pass
    return home / "models"


def model_folders() -> list[tuple[str, Path]]:
    """Folders where providers keep models, when they can be found on this PC."""
    folders = []
    ollama = os.environ.get("OLLAMA_MODELS") or _user_env("OLLAMA_MODELS") or str(Path.home() / ".ollama" / "models")
    folders.append(("ollama", Path(ollama)))
    lmstudio = _lmstudio_folder()
    if lmstudio.exists():
        folders.append(("lmstudio", lmstudio))
    return folders


def disk_info(label: str, path: Path) -> dict:
    """Space on the drive that holds `path` (the nearest existing parent)."""
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
    except OSError:
        return {"label": label, "path": str(path), **unavailable("READ_FAILED")}
    return {
        "label": label,
        "path": str(path),
        "drive": probe.anchor or str(probe),
        "status": "ok",
        "total_bytes": usage.total,
        "free_bytes": usage.free,
    }


def disks(data_dir: Path) -> list[dict]:
    return [disk_info("data", data_dir)] + [disk_info(label, p) for label, p in model_folders()]


def snapshot(data_dir: Path, voice_status: Callable[[], dict] | None = None) -> dict:
    return {
        "cpu": cpu_info(),
        "ram": ram_info(),
        "gpu": gpu_info(),
        "disks": disks(data_dir),
        "voice": voice_status() if voice_status else unavailable("NOT_LOADED"),
    }


class SystemCache:
    """GET /api/system is polled every ~2 s; reading NVML and disks that often is wasteful."""

    def __init__(self, ttl: float = CACHE_SECONDS):
        # psutil's first cpu_percent(None) call always returns 0.0; prime it so the first real
        # reading (about 2 s later) is the usage since now.
        psutil.cpu_percent(interval=None)
        self.ttl = ttl
        self._value: dict | None = None
        self._at = 0.0
        self._lock = threading.Lock()

    def get(self, build: Callable[[], dict]) -> dict:
        with self._lock:
            now = time.monotonic()
            if self._value is None or now - self._at >= self.ttl:
                self._value, self._at = build(), now
            return self._value
