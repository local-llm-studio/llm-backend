"""Optional extras, installed into the app's own Python when the user asks (first-run wizard,
Phase 7 item 33). The package lists are fixed here (tests check them against pyproject.toml);
nothing from the request goes on the pip command line. pip downloads from PyPI, so this runs
only after the user confirms in the UI.
"""

import importlib.util
import logging
import os
import site
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .errors import AppError

log = logging.getLogger(__name__)

EXTRAS: dict[str, dict] = {
    "voice": {
        "packages": [
            "faster-whisper>=1.1",
            "transformers>=4.40",
            "torch>=2.2",
            "numpy>=1.26",
            "huggingface-hub>=0.23",
            "uroman>=1.3",
        ],
        "modules": ["faster_whisper", "transformers", "torch", "numpy", "huggingface_hub", "uroman"],
        "approx_mb": 1200,  # torch (CPU build) is most of it
    },
    "rag": {
        "packages": ["sqlite-vec>=0.1.6", "pypdf>=5.0", "defusedxml>=0.7"],
        "modules": ["sqlite_vec", "pypdf", "defusedxml"],
        "approx_mb": 10,
    },
    "translate": {
        "packages": ["ctranslate2>=4.4", "sentencepiece>=0.2", "huggingface-hub>=0.23"],
        "modules": ["ctranslate2", "sentencepiece", "huggingface_hub"],
        "approx_mb": 60,
    },
    "agent": {"packages": ["send2trash>=1.8"], "modules": ["send2trash"], "approx_mb": 1},
    # Phase 14 item 114: scanned PDF pages are rendered to images for Tesseract
    "ocr": {"packages": ["pypdfium2>=5.14", "pillow>=13.0"], "modules": ["pypdfium2", "PIL"], "approx_mb": 15},
    # Phase 14 item 115: the phone listener's certificates and the pairing QR code
    "remote": {"packages": ["cryptography>=46", "segno>=1.6"], "modules": ["cryptography", "segno"], "approx_mb": 10},
    # Phase 14 item 116: the agent's browser (Chromium itself downloads separately, Settings › Agent)
    "browser": {"packages": ["playwright>=1.64"], "modules": ["playwright"], "approx_mb": 45},
}
LOG_LINES = 40


def extras_dir() -> Path | None:
    """The desktop app's folder for extras, in the data folder (EXTRAS_DIR, set by the shell), so a
    new install or an update keeps them; None: into this Python (a developer's venv)."""
    raw = os.environ.get("EXTRAS_DIR", "").strip()
    return Path(raw) if raw else None


def pip_target() -> list[str]:
    """pip arguments that install into extras_dir(), made first; empty without one."""
    target = extras_dir()
    if target is None:
        return []
    target.mkdir(parents=True, exist_ok=True)
    return ["--upgrade", "--target", str(target)]


def installed(name: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in EXTRAS[name]["modules"])


@dataclass
class InstallJob:
    name: str
    state: str = "running"  # running | done | error | cancelled
    log: list[str] = field(default_factory=list)
    returncode: int | None = None

    def as_dict(self) -> dict:
        return {"name": self.name, "state": self.state, "log": self.log[-LOG_LINES:], "returncode": self.returncode}


class Installer:
    """One pip run at a time, in a background thread."""

    def __init__(self, runner=None):
        self.job: InstallJob | None = None
        self._lock = threading.Lock()
        self._runner = runner or self._pip
        self._proc: subprocess.Popen | None = None

    def start(self, name: str) -> InstallJob:
        if name not in EXTRAS:
            raise AppError("UNKNOWN_EXTRA", 404, name=name)
        with self._lock:
            if self.job and self.job.state == "running":
                raise AppError("INSTALL_BUSY", 409, name=self.job.name)
            if self._proc is not None and self._proc.poll() is None:
                raise AppError("INSTALL_BUSY", 409, name=self.job.name if self.job else name)  # still stopping
            self.job = InstallJob(name)
        threading.Thread(target=self._run, args=(self.job,), daemon=True).start()
        return self.job

    def _run(self, job: InstallJob) -> None:
        try:
            job.returncode = self._runner(EXTRAS[job.name]["packages"], job.log)
            if job.state != "cancelled":
                job.state = "done" if job.returncode == 0 else "error"
        except Exception as e:
            log.exception("Installing %s failed", job.name)
            job.log.append(str(e)[:300])
            job.state = "error"
        target = extras_dir()
        if target is not None:
            # on sys.path since start (sitecustomize.py); this reads the new .pth files too
            site.addsitedir(str(target))
        importlib.invalidate_caches()

    def cancel(self) -> InstallJob | None:
        """Stop pip (packages it already finished stay installed, as pip leaves them)."""
        job = self.job
        if job and job.state == "running":
            job.state = "cancelled"
            if self._proc is not None:
                self._proc.kill()
        return job

    def _pip(self, packages: list[str], out: list[str]) -> int:
        cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input"]
        cmd += [*pip_target(), *packages]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            creationflags=flags,
        ) as p:
            self._proc = p
            for line in p.stdout or []:
                line = line.rstrip()
                if line:
                    out.append(line[:300])
                    del out[:-200]
            return p.wait()
