"""Python for "Run" in answers (PHASE11.md item 85): Pyodide 0.28.3, downloaded once.

The core files are pinned by SHA-256 here; the packages (numpy, pandas, matplotlib and what they
need) are pinned by the package list, itself pinned. Every file is checked before it is kept, so
what the sandbox runs is exactly the published Pyodide. Files land in DATA_DIR/pyodide/<version>
and are served to the sandbox by routers/sandbox.py; nothing is loaded from the internet when code
runs.
"""

import asyncio
import hashlib
import json
import logging
import shutil
from pathlib import Path

import httpx

from ..errors import AppError

log = logging.getLogger(__name__)

VERSION = "0.28.3"
BASE_URL = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"
CORE = {
    "pyodide.js": ("24a458425dcb4ea9836eb5ce26701d18cb769374e2b79247602ba605bf093278", 17331),
    "pyodide.asm.js": ("b22e5831eade9ff10e6fe2c811c68688cd91f10154377b4f80debcf5bafa1e56", 1073033),
    "pyodide.asm.wasm": ("5effb6a1a6cc4a1a85bec4622701aa797c031e1de923cbbaf2ad47abdc4ab325", 8645967),
    "python_stdlib.zip": ("71fee17f88a6260ec8c9c7c063533ee59c021fdc88a1ce76247378d3c4a35f4c", 2416866),
    "pyodide-lock.json": ("f6e6f42f451f42affbbcddb00e8c9a3278dcbf399f57aab9f3f568839a7ff4a6", 109732),
}
PACKAGES = ("numpy", "pandas", "matplotlib")
MAX_FILE_BYTES = 60_000_000


def folder(data_dir: Path) -> Path:
    return data_dir / "pyodide" / VERSION


def _wanted(lock: dict) -> dict[str, str]:
    """file name -> sha256 of the packages to keep, with everything they depend on."""
    pk = lock["packages"]
    seen: set[str] = set()

    def walk(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        for d in pk[name].get("depends", []):
            walk(d)

    for name in PACKAGES:
        walk(name)
    return {pk[n]["file_name"]: pk[n]["sha256"] for n in sorted(seen)}


def allowed_files(data_dir: Path) -> set[str]:
    """The names the sandbox may load: the core files and the packages in the pinned list."""
    lock_path = folder(data_dir) / "pyodide-lock.json"
    names = set(CORE)
    if lock_path.is_file():
        try:
            names |= set(_wanted(json.loads(lock_path.read_text(encoding="utf-8"))))
        except (ValueError, KeyError):
            pass
    return names


def installed(data_dir: Path) -> bool:
    d = folder(data_dir)
    return all((d / name).is_file() for name in allowed_files(data_dir)) and (d / "pyodide-lock.json").is_file()


class PyodideSetup:
    """Downloads the files in the background; one download at a time."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self._task: asyncio.Task | None = None
        self.progress: dict = {"state": "idle", "done": 0, "total": 0, "bytes": 0, "error": None}

    def status(self) -> dict:
        return {"installed": installed(self.data_dir), "version": VERSION, **self.progress}

    def start(self) -> dict:
        if self._task and not self._task.done():
            raise AppError("PYTHON_DOWNLOAD_BUSY", 409)
        self._task = asyncio.create_task(self._run())  # first: without a loop nothing is marked
        self.progress = {"state": "downloading", "done": 0, "total": 0, "bytes": 0, "error": None}
        return self.status()

    async def wait(self) -> None:
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _fetch(self, client: httpx.AsyncClient, name: str, sha256: str, dest: Path) -> None:
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha256:
            return  # kept from an earlier download
        part = dest.with_suffix(dest.suffix + ".part")
        digest = hashlib.sha256()
        size = 0
        try:
            async with client.stream("GET", BASE_URL + name) as r:
                if r.status_code != 200:
                    raise AppError("PYTHON_DOWNLOAD_FAILED", reason="download_http", http=r.status_code)
                with part.open("wb") as f:
                    async for chunk in r.aiter_bytes():
                        size += len(chunk)
                        if size > MAX_FILE_BYTES:
                            raise AppError("PYTHON_DOWNLOAD_FAILED", reason="too_large")
                        digest.update(chunk)
                        f.write(chunk)
                        self.progress["bytes"] += len(chunk)
        except asyncio.CancelledError:
            part.unlink(missing_ok=True)  # Cancel: nothing half-downloaded is kept
            raise
        if digest.hexdigest() != sha256:
            part.unlink(missing_ok=True)
            raise AppError("PYTHON_DOWNLOAD_FAILED", reason="checksum", file=name)
        part.replace(dest)

    async def _run(self) -> None:
        d = folder(self.data_dir)
        d.mkdir(parents=True, exist_ok=True)
        try:
            async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
                lock_sha = CORE["pyodide-lock.json"][0]
                await self._fetch(client, "pyodide-lock.json", lock_sha, d / "pyodide-lock.json")
                wanted = _wanted(json.loads((d / "pyodide-lock.json").read_text(encoding="utf-8")))
                files = {**{n: s for n, (s, _) in CORE.items()}, **wanted}
                self.progress["total"] = len(files)
                for name, sha in files.items():
                    await self._fetch(client, name, sha, d / name)
                    self.progress["done"] += 1
            self.progress["state"] = "done"
        except asyncio.CancelledError:
            self.progress = {"state": "idle", "done": 0, "total": 0, "bytes": 0, "error": None}
        except AppError as e:
            self.progress.update(state="failed", error=e.body()["error"])
        except (httpx.HTTPError, OSError) as e:
            log.warning("Python download failed", exc_info=True)
            error = {"code": "PYTHON_DOWNLOAD_FAILED", "params": {"reason": "download_network", "detail": str(e)[:200]}}
            self.progress.update(state="failed", error=error)

    def cancel(self) -> None:
        """Stop the download; finished files are kept for the next try."""
        if self._task and not self._task.done():
            self._task.cancel()

    def remove(self) -> None:
        if self._task and not self._task.done():
            raise AppError("PYTHON_DOWNLOAD_BUSY", 409)
        shutil.rmtree(self.data_dir / "pyodide", ignore_errors=True)
        self.progress = {"state": "idle", "done": 0, "total": 0, "bytes": 0, "error": None}
