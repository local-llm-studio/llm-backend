"""Video from text or a picture (Phase 14 item 118), on this PC.

- Model: Wan 2.2 TI2V-5B (Wan-AI, Apache-2.0), diffusers format, pinned to one revision; text to
  video and picture to video, 1280x704 at 24 frames a second, up to 5 seconds. About 34 GB.
- Libraries: PyTorch with CUDA 12.8 (RTX 50 cards need it) and diffusers, installed with pip into
  DATA_DIR/video/site, never into the app's own Python (whose PyTorch is the CPU build for voice).
- A video runs in its own process (app/video_worker.py) with that folder first on the path, one at
  a time, with a time limit; its progress lines update the row. The chat models are taken out of
  graphics memory first when the provider can do that.
- Nothing here runs on its own: setup and each video start only from the Video page.
"""

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import Video

log = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[2]
MODEL = {
    "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    "revision": "b8fff7315c768468a5333511427288870b2e9635",  # checked 2026-10-19
    "license": "Apache-2.0",
    "bytes": 34_210_000_000,
    "patterns": ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"],
}
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
PACKAGES = [
    "torch>=2.8",  # from TORCH_INDEX: the CUDA 12.8 build
    "diffusers>=0.35",  # Wan 2.2 pipelines
    "transformers>=4.55",
    "accelerate>=1.10",
    "ftfy>=6.3",
    "imageio>=2.37",
    "imageio-ffmpeg>=0.6",
    "safetensors>=0.6",
    "huggingface-hub>=0.34",
    "sentencepiece>=0.2",
    "pillow>=11",
]
PACKAGES_APPROX_GB = 4
SIZES = {"landscape": (1280, 704), "portrait": (704, 1280)}
FPS = 24
SECONDS = (2, 3, 4, 5)
STEPS = {"fast": 20, "standard": 30, "best": 50}
TIMEOUT_S = 2 * 3600
INSTALL_TIMEOUT_S = 3 * 3600


def root(data_dir: Path) -> Path:
    return data_dir / "video"


def site_dir(data_dir: Path) -> Path:
    return root(data_dir) / "site"


def model_dir(data_dir: Path) -> Path:
    return root(data_dir) / "models" / "wan2.2-ti2v-5b"


def videos_dir(data_dir: Path) -> Path:
    return data_dir / "videos"


def libraries_installed(data_dir: Path) -> bool:
    site = site_dir(data_dir)
    return (site / "torch").is_dir() and (site / "diffusers").is_dir() and (site / ".lls-complete").is_file()


def model_installed(data_dir: Path) -> bool:
    return (model_dir(data_dir) / ".lls-complete").is_file()


# What the model needs (Phase 14, asked 2026-10-19: check the PC before suggesting the download).
# VRAM: the 5B model in bfloat16 with CPU offload; below 12 GB it does not fit at all. RAM: the parts
# waiting on the CPU (text encoder, transformer) need room. These are estimates from the model's
# size, not measured here (the development laptop cannot run it).
NEED_VRAM_GB = 16
MIN_VRAM_GB = 12
NEED_RAM_GB = 32
MIN_RAM_GB = 16
DISK_HEADROOM_GB = 5


def machine_check(data_dir: Path) -> dict:
    """This PC against what video needs: "ok" (recommended), "maybe" (may run out of memory or be
    very slow) or "no" (it cannot run, or there is not enough disk space), with the reasons."""
    from .. import system

    gpu, ram = system.gpu_info(), system.ram_info()
    need_disk = (MODEL["bytes"] + PACKAGES_APPROX_GB * 1024**3) / 1024**3 + DISK_HEADROOM_GB
    try:
        free_disk = shutil.disk_usage(data_dir).free / 1024**3
    except OSError:
        free_disk = None
    vram = gpu["vram_total_bytes"] / 1024**3 if gpu.get("status") == "ok" else None
    ram_gb = ram["total_bytes"] / 1024**3 if ram.get("status") == "ok" else None
    reasons: list[str] = []
    verdict = "ok"

    def worse(level: str) -> None:
        nonlocal verdict
        order = {"ok": 0, "maybe": 1, "no": 2}
        if order[level] > order[verdict]:
            verdict = level

    if vram is None:
        reasons.append("no_gpu")
        worse("no")
    elif vram < MIN_VRAM_GB:
        reasons.append("low_vram")
        worse("no")
    elif vram < NEED_VRAM_GB:
        reasons.append("tight_vram")
        worse("maybe")
    if ram_gb is not None and ram_gb < MIN_RAM_GB - 1:
        reasons.append("low_ram")
        worse("no")
    elif ram_gb is not None and ram_gb < NEED_RAM_GB - 1:  # "32 GB" sticks report a little less
        reasons.append("tight_ram")
        worse("maybe")
    if free_disk is not None and free_disk < need_disk:
        reasons.append("low_disk")
        worse("no")
    return {
        "verdict": verdict,
        "reasons": reasons,
        "gpu": gpu.get("name") if gpu.get("status") == "ok" else None,
        "vram_gb": round(vram, 1) if vram is not None else None,
        "ram_gb": round(ram_gb, 1) if ram_gb is not None else None,
        "disk_free_gb": round(free_disk, 1) if free_disk is not None else None,
        "need": {"vram_gb": NEED_VRAM_GB, "ram_gb": NEED_RAM_GB, "disk_gb": round(need_disk)},
    }


def frames_for(seconds: int) -> int:
    """Wan wants 4k+1 frames: 2 s -> 49, 5 s -> 121."""
    return (seconds * FPS // 4) * 4 + 1


def _folder_bytes(folder: Path) -> int:
    total = 0
    for dirpath, _, files in os.walk(folder):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


def worker_env(data_dir: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME",)}
    env["PYTHONPATH"] = str(site_dir(data_dir))
    # the desktop app's Python ignores PYTHONPATH (its ._pth file); its sitecustomize.py reads this
    env["LLS_SITE_DIRS"] = str(site_dir(data_dir))
    env["PYTHONNOUSERSITE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["HF_HUB_CACHE"] = str(root(data_dir) / "hf-cache")
    return env


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


class VideoSetup:
    """Libraries, then the model, in a background thread (the user asked on the Video page)."""

    def __init__(self, data_dir: Path, runner: Callable[[list[str], dict, str | None, int], int] | None = None):
        self.data_dir = data_dir
        self.state = "idle"  # idle | libraries | model | error
        self.error: str | None = None
        self.log: list[str] = []
        self._run = runner or self._subprocess
        self._proc: subprocess.Popen | None = None
        self._cancelled = False

    def status(self) -> dict:
        model_bytes = _folder_bytes(model_dir(self.data_dir)) if self.state == "model" else 0
        return {
            "libraries": libraries_installed(self.data_dir),
            "model": model_installed(self.data_dir),
            "state": self.state,
            "error": self.error,
            "log": self.log[-8:],
            "model_bytes": model_bytes,
            "model_total": MODEL["bytes"],
            "model_name": "Wan 2.2 TI2V-5B",
            "license": MODEL["license"],
            "libraries_gb": PACKAGES_APPROX_GB,
        }

    def _subprocess(self, args: list[str], env: dict, stdin: str | None, timeout: int) -> int:
        proc = subprocess.Popen(
            args,
            cwd=str(BACKEND_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=_no_window(),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self._proc = proc
        if stdin is not None:
            proc.stdin.write(stdin)
        proc.stdin.close()
        start = time.monotonic()
        for line in proc.stdout:
            line = line.strip()
            if line:
                self.log = [*self.log[-40:], line[:300]]
            if time.monotonic() - start > timeout:
                proc.kill()
                return -1
        return proc.wait()

    def start(self) -> None:
        if self.state in ("libraries", "model"):
            raise AppError("VIDEO_SETUP_BUSY", 409)
        self.error, self.log, self._cancelled = None, [], False
        self.state = "libraries" if not libraries_installed(self.data_dir) else "model"

        def work() -> None:
            try:
                if not libraries_installed(self.data_dir):
                    self.state = "libraries"
                    site = site_dir(self.data_dir)
                    site.mkdir(parents=True, exist_ok=True)
                    args = [sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
                            "--target", str(site), "--upgrade", "--index-url", TORCH_INDEX,
                            "--extra-index-url", "https://pypi.org/simple", *PACKAGES]  # fmt: skip
                    if self._run(args, {**os.environ, "PYTHONNOUSERSITE": "1"}, None, INSTALL_TIMEOUT_S) != 0:
                        raise AppError("VIDEO_SETUP_FAILED", reason="libraries")
                    (site / ".lls-complete").write_text("ok")
                if not model_installed(self.data_dir):
                    self.state = "model"
                    folder = model_dir(self.data_dir)
                    folder.mkdir(parents=True, exist_ok=True)
                    job = {"repo": MODEL["repo"], "revision": MODEL["revision"], "dir": str(folder),
                           "patterns": MODEL["patterns"]}  # fmt: skip
                    args = [sys.executable, "-m", "app.video_worker", "download"]
                    if self._run(args, worker_env(self.data_dir), json.dumps(job), INSTALL_TIMEOUT_S) != 0:
                        raise AppError("VIDEO_SETUP_FAILED", reason="model")
                    (folder / ".lls-complete").write_text(MODEL["revision"])
                self.state = "idle"
            except AppError as e:
                if self._cancelled:
                    self._remove_partial()
                    self.state, self.error = "idle", None
                else:
                    self.state, self.error = "error", e.params.get("reason", e.code)
            except Exception as e:  # noqa: BLE001 - disk or network: say so on the page
                log.warning("Video setup failed: %s", e)
                self.state, self.error = "error", "unknown"
            finally:
                self._proc = None

        threading.Thread(target=work, daemon=True).start()

    def cancel(self) -> None:
        """Stop the install or the download; what was only half done is deleted (frees the space)."""
        if self.state not in ("libraries", "model"):
            return
        self._cancelled = True
        if self._proc is not None:
            self._proc.kill()

    def _remove_partial(self) -> None:
        if not libraries_installed(self.data_dir):
            shutil.rmtree(site_dir(self.data_dir), ignore_errors=True)
        if not model_installed(self.data_dir):
            shutil.rmtree(model_dir(self.data_dir), ignore_errors=True)
        shutil.rmtree(root(self.data_dir) / "hf-cache", ignore_errors=True)

    def remove(self) -> None:
        if self.state in ("libraries", "model"):
            raise AppError("VIDEO_SETUP_BUSY", 409)
        shutil.rmtree(root(self.data_dir), ignore_errors=True)
        self.state, self.error, self.log = "idle", None, []


class VideoJobs:
    """One video at a time; queued ones wait. Progress comes from the worker's PROGRESS lines."""

    def __init__(self, data_dir: Path, engine_getter, starter=None):
        self.data_dir = data_dir
        self._engine = engine_getter
        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._running_id: str | None = None
        self._start = starter or self._spawn
        self.tasks: set[asyncio.Task] = set()

    async def _spawn(self, job: dict):
        return await asyncio.create_subprocess_exec(
            sys.executable, "-m", "app.video_worker", "generate",
            cwd=str(BACKEND_ROOT), env=worker_env(self.data_dir),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            creationflags=_no_window(),
        )  # fmt: skip

    def submit(self, video_id: str, before: Callable[[], object] | None = None) -> None:
        task = asyncio.create_task(self._run(video_id, before))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def _update(self, video_id: str, **fields) -> None:
        with Session(self._engine()) as s:
            v = s.get(Video, video_id)
            if v is None:
                return
            for k, val in fields.items():
                setattr(v, k, val)
            s.add(v)
            s.commit()

    async def _run(self, video_id: str, before) -> None:
        async with self._lock:
            with Session(self._engine()) as s:
                v = s.get(Video, video_id)
                if v is None or v.status != "queued":
                    return
                job = {
                    "model_dir": str(model_dir(self.data_dir)),
                    "prompt": v.model_prompt or v.prompt,
                    "negative": "",
                    "image": str(self.data_dir / v.image_path) if v.image_path else None,
                    "width": v.width,
                    "height": v.height,
                    "frames": v.frames,
                    "steps": v.steps,
                    "seed": v.seed,
                    "fps": FPS,
                    "out": str(videos_dir(self.data_dir) / f"{v.id}.mp4"),
                }
            videos_dir(self.data_dir).mkdir(parents=True, exist_ok=True)
            self._update(video_id, status="running", step=0)
            if before is not None:
                try:
                    await before()  # the chat models out of graphics memory
                except Exception:  # noqa: BLE001 - a model that stays loaded only makes it slower
                    log.info("Could not unload the chat models before the video")
            started = time.monotonic()
            self._running_id = video_id
            err: tuple[str, str] | None = None
            try:
                proc = await self._start(job)
                self._proc = proc
                proc.stdin.write(json.dumps(job).encode())
                await proc.stdin.drain()
                proc.stdin.close()
                tail: list[str] = []

                async def read_err():
                    async for line in proc.stderr:
                        tail[:] = [*tail[-20:], line.decode("utf-8", "replace").rstrip()]

                err_task = asyncio.create_task(read_err())
                async for raw in proc.stdout:
                    line = raw.decode("utf-8", "replace").strip()
                    if line.startswith("PROGRESS "):
                        parts = line.split()
                        if len(parts) == 3 and parts[1].isdigit():
                            self._update(video_id, step=int(parts[1]))
                    elif line.startswith("{") and '"error"' in line:
                        err = (json.loads(line).get("error") or "VIDEO_FAILED", "")
                code = await asyncio.wait_for(proc.wait(), timeout=TIMEOUT_S)
                await err_task
                if code != 0 and err is None:
                    err = ("VIDEO_FAILED", "\n".join(tail[-6:])[:1500])
            except TimeoutError:
                if self._proc:
                    self._proc.kill()
                err = ("VIDEO_FAILED", "timeout")
            except Exception as e:  # noqa: BLE001
                err = ("VIDEO_FAILED", str(e)[:500])
            finally:
                self._proc, self._running_id = None, None
            ms = int((time.monotonic() - started) * 1000)
            out = Path(job["out"])
            with Session(self._engine()) as s:
                current = s.get(Video, video_id)
                stopped = current is not None and current.status == "stopped"
            if stopped:
                out.unlink(missing_ok=True)
            elif err is None and out.is_file():
                self._update(video_id, status="done", path=f"videos/{video_id}.mp4", duration_ms=ms, step=job["steps"])
            else:
                code, detail = err or ("VIDEO_FAILED", "no file")
                self._update(video_id, status="failed", error_code=code, error_detail=detail, duration_ms=ms)

    def stop(self, video_id: str) -> None:
        self._update(video_id, status="stopped")
        if self._running_id == video_id and self._proc is not None:
            self._proc.kill()

    async def shutdown(self) -> None:
        if self._proc is not None:
            self._proc.kill()
        for t in list(self.tasks):
            t.cancel()


def mark_interrupted(engine) -> None:
    """At start: videos that were running or waiting when the app stopped."""
    with Session(engine) as s:
        for v in s.exec(select(Video).where(col(Video.status).in_(("queued", "running")))):
            v.status, v.error_code = "failed", "VIDEO_INTERRUPTED"
            s.add(v)
        s.commit()
