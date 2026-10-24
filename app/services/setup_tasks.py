"""Setup tasks for training, started by a button (Create & Train > Overview > Get ready to train).

Only these fixed commands can run; the user picks a task and, for the training environment, a
CUDA tag checked against a pattern. One task at a time, as a child process; its output is kept
(last lines) for the page to show like a terminal. Nothing runs without a click, and the page
asks before anything that downloads.
"""

import asyncio
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..errors import AppError
from ..models import now
from .training import BACKEND_ROOT, llama_cpp_folder, venv_dir

log = logging.getLogger(__name__)

TASKS = ("train_env", "llama_cpp")
CUDA = re.compile(r"^cu1\d{2}$")
OUTPUT_LINES = 300
VSWHERE = (
    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    / "Microsoft Visual Studio/Installer/vswhere.exe"
)


SUPPORTED = ("3.12", "3.11", "3.10")  # what Unsloth supports (3.13 is not)


def python_spec() -> str | None:
    """A Python that can make the training environment: the py launcher's 3.12 / 3.11 / 3.10, or
    this Python if it is one of those and has venv (the desktop app's embedded Python has not)."""
    launcher = shutil.which("py")
    if launcher:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            out = subprocess.run(
                [launcher, "-0p"], capture_output=True, text=True, timeout=15, creationflags=flags
            ).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        for version in SUPPORTED:
            if re.search(rf"-V:{re.escape(version)}(?![0-9])|-{re.escape(version)}-64(?![0-9])", out):
                return f"py -{version}"
    here = f"{sys.version_info.major}.{sys.version_info.minor}"
    has_venv = (Path(sys.base_prefix) / "Lib" / "venv").is_dir()
    if here in SUPPORTED and has_venv:
        return sys.executable
    return None


def suggest_cuda(capability: tuple[int, int] | None) -> str:
    """The PyTorch CUDA build for this card: compute capability 12.x has kernels
    only from the CUDA 12.8 builds; older cards use 12.6."""
    return "cu128" if capability and capability[0] >= 12 else "cu126"


def command(task: str, cuda: str) -> list[str]:
    if task == "train_env":
        if not CUDA.fullmatch(cuda):
            raise AppError("TRAINING_INVALID", field="cuda")
        spec = python_spec()
        if spec is None:
            raise AppError("PYTHON_FOR_TRAINING_MISSING", 409)
        script = BACKEND_ROOT / "training" / "setup_env.ps1"
        shell = shutil.which("powershell") or "powershell"
        return [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-Python",
            spec,
            "-Cuda",
            cuda,
            "-Venv",
            str(venv_dir()),
        ]
    if task == "llama_cpp":
        from ..config import settings
        from . import llama_server

        # the built-in engine's files, when downloaded, are the same release: no second download
        engine = llama_server.engine_dir(settings.data_dir)
        folder = str(llama_cpp_folder())
        return [sys.executable, "-m", "training.setup_llama_cpp", "--folder", folder, "--engine-dir", str(engine)]
    raise AppError("TRAINING_INVALID", field="task")


def visual_cpp() -> bool | None:
    """Visual Studio (Build Tools) with the C++ compiler; None when this cannot be checked."""
    if sys.platform != "win32" or not VSWHERE.is_file():
        return None
    try:
        out = subprocess.run(
            [
                str(VSWHERE),
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.stdout.strip())


@dataclass
class SetupTask:
    task: str
    status: str = "running"  # running | finished | failed | stopped
    exit_code: int | None = None
    output: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: now().isoformat())
    finished_at: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class SetupRunner:
    def __init__(self) -> None:
        self.current: SetupTask | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._task: asyncio.Task | None = None

    def busy(self) -> bool:
        return self.current is not None and self.current.status == "running"

    def start(self, task: str, cuda: str = "cu126") -> SetupTask:
        if self.busy():
            raise AppError("TRAINING_BUSY", 409)
        argv = command(task, cuda)
        self.current = SetupTask(
            task=task,
            output=[f"> {Path(argv[0]).name} {' '.join(argv[1:])}"],  # the command, as in a terminal
        )
        self._task = asyncio.create_task(self._run(self.current, argv))
        return self.current

    def stop(self) -> SetupTask | None:
        if self.busy() and self._proc and self._proc.returncode is None:
            from ..agent.command import kill_tree

            kill_tree(self._proc.pid)
            assert self.current is not None
            self.current.status = "stopped"
        return self.current

    def shutdown(self) -> None:
        self.stop()
        if self._task:
            self._task.cancel()

    async def _run(self, job: SetupTask, argv: list[str]) -> None:
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(BACKEND_ROOT),
                env=env,
                creationflags=flags,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            assert self._proc.stdout is not None
            async for raw in self._proc.stdout:
                # pip draws progress bars with carriage returns: keep the last state of each line
                for part in raw.decode("utf-8", "replace").rstrip().split("\r"):
                    if part.strip():
                        job.output = [*job.output, part[-400:]][-OUTPUT_LINES:]
            job.exit_code = await self._proc.wait()
            if job.status == "running":
                job.status = "finished" if job.exit_code == 0 else "failed"
        except OSError as e:
            job.status = "failed"
            job.output = [*job.output, f"ERROR: {e}"]
        finally:
            job.finished_at = now().isoformat()
            self._proc = None
