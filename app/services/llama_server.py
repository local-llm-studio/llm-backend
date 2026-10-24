"""The built-in engine for My AI: llama.cpp's llama-server runs the AI's GGUF file, so a chat with
the AI works without LM Studio or Ollama (Settings › My AI › Engine: "In the app").

Settings › My AI downloads the program: one pinned GitHub release, the Vulkan build (any GPU
vendor, with CPU fallback), checked by SHA-256 and unpacked with checked names and sizes. The
server listens only on 127.0.0.1, on a free port, with a random API key made at each start, and
runs one model at a time; it stops after the idle time, when another model is asked for, and when
the app stops. Nothing is sent anywhere.
"""

import asyncio
import hashlib
import logging
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath

import httpx

from ..errors import AppError

log = logging.getLogger(__name__)

ENGINE = {
    "tag": "b11518",
    "url": "https://github.com/ggml-org/llama.cpp/releases/download/b11518/llama-b11518-bin-win-vulkan-x64.zip",
    "sha256": "376ce96c4dc99407b6518757b26c7a734f1482ffc47e5d29a5bfcacb4197d186",
    "bytes": 33_445_979,
    "exe": "llama-server.exe",
}
MAX_ZIP_ENTRY = 200_000_000
MAX_ZIP_TOTAL = 500_000_000
LOAD_SECONDS = 300  # a large GGUF on a slow disk takes a while to load
IDLE_SECONDS = 15 * 60
LOG_TAIL = 2000


def root(data_dir: Path) -> Path:
    return data_dir / "llama"


def engine_dir(data_dir: Path) -> Path:
    return root(data_dir) / "engine" / ENGINE["tag"]


def installed(data_dir: Path) -> bool:
    return (engine_dir(data_dir) / ENGINE["exe"]).is_file()


def safe_extract(zip_path: Path, dest: Path) -> None:
    """Unpack only plain relative names, within size limits (zip-slip and zip-bomb guards)."""
    total = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = PurePosixPath(info.filename)
            if info.is_dir():
                continue
            if name.is_absolute() or ".." in name.parts or ":" in info.filename or "\\" in info.filename:
                raise AppError("LLAMA_SETUP_FAILED", reason="unsafe_name", file=info.filename[:100])
            total += info.file_size
            if info.file_size > MAX_ZIP_ENTRY or total > MAX_ZIP_TOTAL:
                raise AppError("LLAMA_SETUP_FAILED", reason="too_large")
            target = dest.joinpath(*name.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_args(exe: Path, gguf: Path, alias: str, port: int, device: str, context: int) -> list[str]:
    """llama-server's command line (an argument list: no shell). --jinja applies the model's own
    chat template, which tool calls need; the web page is off (only the API is used). The API key
    is not on the command line, which other programs can read: see server_env."""
    return [
        str(exe), "-m", str(gguf), "--alias", alias, "--host", "127.0.0.1", "--port", str(port),
        "-c", str(context), "-ngl", "999" if device == "gpu" else "0", "--jinja", "--no-webui",
    ]  # fmt: skip


def server_env(key: str) -> dict[str, str]:
    """The environment of llama-server: this app's, plus the API key (LLAMA_API_KEY)."""
    return {**os.environ, "LLAMA_API_KEY": key}


class LlamaEngine:
    """The program's download and the one running server."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self._task: asyncio.Task | None = None
        self.progress: dict = {"state": "idle", "bytes": 0, "total": 0, "error": None}
        self._proc: subprocess.Popen | None = None
        self._running: tuple[str, str, int] | None = None  # (gguf, device, context)
        self.alias = ""
        self.base_url = ""
        self.api_key = ""
        self.last_used = 0.0
        self.tool_support: dict[str, bool] = {}  # per GGUF: False once its chat template refused tools
        self._lock = asyncio.Lock()  # one start at a time
        self._stop_lock = threading.Lock()  # stop() is also called from the idle check's thread

    # --- the program --------------------------------------------------------------------------

    def status(self) -> dict:
        running = self._proc is not None and self._proc.poll() is None
        return {
            "installed": installed(self.data_dir),
            "version": ENGINE["tag"],
            "bytes": ENGINE["bytes"],
            "running": running,
            "model": self.alias if running else None,
            "download": dict(self.progress),
        }

    def start_download(self) -> dict:
        if self._task and not self._task.done():
            raise AppError("LLAMA_SETUP_BUSY", 409)
        self._task = asyncio.create_task(self._download())
        self.progress = {"state": "downloading", "bytes": 0, "total": ENGINE["bytes"], "error": None}
        return self.status()

    async def wait(self) -> None:
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _download(self) -> None:
        zip_path = root(self.data_dir) / "engine" / f"{ENGINE['tag']}.zip"
        part = zip_path.with_suffix(".zip.part")
        tmp = engine_dir(self.data_dir).with_suffix(".tmp")
        try:
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
                async with client.stream("GET", ENGINE["url"]) as r:
                    if r.status_code != 200:
                        raise AppError("LLAMA_SETUP_FAILED", reason="download_http", http=r.status_code)
                    with part.open("wb") as f:
                        async for chunk in r.aiter_bytes():
                            digest.update(chunk)
                            f.write(chunk)
                            self.progress["bytes"] += len(chunk)
            if digest.hexdigest() != ENGINE["sha256"]:
                raise AppError("LLAMA_SETUP_FAILED", reason="checksum")
            part.replace(zip_path)
            shutil.rmtree(tmp, ignore_errors=True)
            safe_extract(zip_path, tmp)
            if not (tmp / ENGINE["exe"]).is_file():
                raise AppError("LLAMA_SETUP_FAILED", reason="no_program")
            tmp.replace(engine_dir(self.data_dir))
            zip_path.unlink(missing_ok=True)
            self.progress["state"] = "done"
        except asyncio.CancelledError:
            self.progress = {"state": "idle", "bytes": 0, "total": 0, "error": None}
        except AppError as e:
            self.progress.update(state="failed", error=e.body()["error"])
        except (httpx.HTTPError, OSError, zipfile.BadZipFile) as e:
            log.warning("llama.cpp download failed", exc_info=True)
            err = {"code": "LLAMA_SETUP_FAILED", "params": {"reason": "download_network", "detail": str(e)[:200]}}
            self.progress.update(state="failed", error=err)
        finally:
            part.unlink(missing_ok=True)  # nothing half-downloaded is kept
            shutil.rmtree(tmp, ignore_errors=True)

    def cancel(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()

    def remove(self) -> None:
        if self._task and not self._task.done():
            raise AppError("LLAMA_SETUP_BUSY", 409)
        self.stop()
        shutil.rmtree(root(self.data_dir) / "engine", ignore_errors=True)
        self.progress = {"state": "idle", "bytes": 0, "total": 0, "error": None}

    # --- the server ---------------------------------------------------------------------------

    async def ensure(self, gguf: Path, alias: str, device: str, context: int) -> tuple[str, str]:
        """(base URL, API key) of a server that has `gguf` loaded; started when needed."""
        async with self._lock:
            wanted = (str(gguf), device, context)
            if self._proc is not None and self._proc.poll() is None and self._running == wanted:
                self.last_used = time.monotonic()
                return self.base_url, self.api_key
            self.stop()
            exe = engine_dir(self.data_dir) / ENGINE["exe"]
            if not exe.is_file():
                raise AppError("LLAMA_NOT_INSTALLED", 409)
            if not gguf.is_file():
                raise AppError("MYAI_FILE_MISSING", 409, file=gguf.name)
            port, key = free_port(), secrets.token_urlsafe(24)
            log_path = root(self.data_dir) / "server.log"
            log_file = log_path.open("wb")
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            try:
                self._proc = subprocess.Popen(
                    server_args(exe, gguf, alias, port, device, context),
                    env=server_env(key),
                    cwd=str(exe.parent),
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                )
            except OSError as e:
                raise AppError("LLAMA_START_FAILED", 502, detail=str(e)[:300]) from e
            finally:
                log_file.close()  # the child keeps its own handle
            self.base_url, self.api_key, self.alias = f"http://127.0.0.1:{port}", key, alias
            await self._wait_ready(log_path)
            self._running, self.last_used = wanted, time.monotonic()
            return self.base_url, self.api_key

    async def _wait_ready(self, log_path: Path) -> None:
        """/health answers 503 while the model loads and 200 once it can answer."""
        deadline = time.monotonic() + LOAD_SECONDS
        auth = {"Authorization": f"Bearer {self.api_key}"}  # accepted whether /health needs the key or not
        async with httpx.AsyncClient(base_url=self.base_url, timeout=5.0, headers=auth) as client:
            while time.monotonic() < deadline:
                if self._proc is None or self._proc.poll() is not None:
                    raise AppError("LLAMA_START_FAILED", 502, detail=self._log_tail(log_path))
                try:
                    if (await client.get("/health")).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass  # not listening yet
                await asyncio.sleep(0.5)
        self.stop()
        raise AppError("LLAMA_START_FAILED", 502, detail="timeout")

    @staticmethod
    def _log_tail(path: Path) -> str:
        try:
            return path.read_bytes()[-LOG_TAIL:].decode("utf-8", "replace").strip()
        except OSError:
            return ""

    def stop(self) -> None:
        with self._stop_lock:
            proc, self._proc, self._running = self._proc, None, None
            if proc is not None and proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    log.warning("llama-server did not stop within 10 s")

    def unload_if_idle(self, idle_seconds: float = IDLE_SECONDS) -> bool:
        """Stop the server after `idle_seconds` without a request (frees the GPU memory)."""
        if self._proc is None or self._proc.poll() is not None or self._lock.locked():
            return False
        if time.monotonic() - self.last_used < idle_seconds:
            return False
        self.stop()
        return True

    def shutdown(self) -> None:
        self.cancel()
        self.stop()
