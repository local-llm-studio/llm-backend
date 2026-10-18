"""Image generation with stable-diffusion.cpp (PHASE12.md item 99).

Settings › System downloads the program (one pinned GitHub release, Vulkan build, which also has
CPU backends) and one model (pinned Hugging Face file). Every file is checked by SHA-256 before it
is kept; the zip is unpacked with checked names and sizes. A picture is made by running sd-cli
with an argument list (no shell) and a time limit; the PNG becomes an attachment of an assistant
message. Nothing is sent anywhere when a picture is made.
"""

import asyncio
import hashlib
import logging
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

import httpx

from ..errors import AppError

log = logging.getLogger(__name__)

ENGINE = {
    "tag": "master-970-2f016e8",
    "url": "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-970-2f016e8/"
    "sd-master-2f016e8-bin-win-vulkan-x64.zip",
    "sha256": "c9ce9278c43fae4dd8e07baab7bab02aa7ef8893ed6f4d9f4494a2c709becc86",
    "exe": "sd-cli.exe",
}
MODELS = {
    "sd15": {
        "name": "Stable Diffusion 1.5",
        "file": "v1-5-pruned-emaonly.safetensors",
        "url": "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors",
        "sha256": "6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa",
        "bytes": 4_265_146_304,
        "steps": 20,
        "cfg": 7.0,
        "license": "CreativeML OpenRAIL-M",
        "extra": ["--vae-tiling"],
    },
    "sdxl-turbo": {
        "name": "SDXL-Turbo",
        "file": "sd_xl_turbo_1.0_fp16.safetensors",
        "url": "https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors",
        "sha256": "e869ac7d6942cb327d68d5ed83a40447aadf20e0c3358d98b2cc9e270db0da26",
        "bytes": 6_938_078_334,
        "steps": 4,
        "cfg": 1.0,
        "license": "Stability AI Non-Commercial Research Community License",
        "extra": ["--vae-tiling", "--offload-to-cpu"],
    },
}
MAX_ZIP_ENTRY = 200_000_000
MAX_ZIP_TOTAL = 500_000_000
RUN_SECONDS = 900
SIZES = (256, 384, 512, 640, 768, 1024)


def root(data_dir: Path) -> Path:
    return data_dir / "images"


def engine_dir(data_dir: Path) -> Path:
    return root(data_dir) / "engine" / ENGINE["tag"]


def model_path(data_dir: Path, key: str) -> Path:
    return root(data_dir) / "models" / MODELS[key]["file"]


def engine_installed(data_dir: Path) -> bool:
    return (engine_dir(data_dir) / ENGINE["exe"]).is_file()


def installed_models(data_dir: Path) -> list[str]:
    return [k for k in MODELS if model_path(data_dir, k).is_file()]


def safe_extract(zip_path: Path, dest: Path) -> None:
    """Unpack only plain relative names, within size limits (zip-slip and zip-bomb guards)."""
    total = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = PurePosixPath(info.filename)
            if info.is_dir():
                continue
            if name.is_absolute() or ".." in name.parts or ":" in info.filename or "\\" in info.filename:
                raise AppError("IMAGE_SETUP_FAILED", reason="unsafe_name", file=info.filename[:100])
            total += info.file_size
            if info.file_size > MAX_ZIP_ENTRY or total > MAX_ZIP_TOTAL:
                raise AppError("IMAGE_SETUP_FAILED", reason="too_large")
            target = dest.joinpath(*name.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


class ImageSetup:
    """Downloads in the background; one at a time."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self._task: asyncio.Task | None = None
        self.progress: dict = {"state": "idle", "file": "", "bytes": 0, "total": 0, "error": None}
        self.lock = asyncio.Lock()  # one picture at a time

    def status(self) -> dict:
        return {
            "engine": engine_installed(self.data_dir),
            "models": installed_models(self.data_dir),
            "available": [
                {"key": k, "name": m["name"], "bytes": m["bytes"], "license": m["license"]} for k, m in MODELS.items()
            ],
            **self.progress,
        }

    def start(self, key: str) -> dict:
        if key not in MODELS:
            raise AppError("INVALID_SETTING", key="images.model")
        if self._task and not self._task.done():
            raise AppError("IMAGE_SETUP_BUSY", 409)
        self._task = asyncio.create_task(self._run(key))  # first: without a loop nothing is marked
        self.progress = {"state": "downloading", "file": "", "bytes": 0, "total": 0, "error": None}
        return self.status()

    async def wait(self) -> None:
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _fetch(self, client: httpx.AsyncClient, url: str, sha256: str, dest: Path, label: str) -> None:
        if dest.is_file():
            return
        part = dest.with_suffix(dest.suffix + ".part")
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        self.progress.update(file=label, bytes=0, total=0)
        try:
            async with client.stream("GET", url) as r:
                if r.status_code != 200:
                    raise AppError("IMAGE_SETUP_FAILED", reason="download_http", http=r.status_code)
                self.progress["total"] = int(r.headers.get("content-length") or 0)
                with part.open("wb") as f:
                    async for chunk in r.aiter_bytes():
                        digest.update(chunk)
                        f.write(chunk)
                        self.progress["bytes"] += len(chunk)
        except asyncio.CancelledError:
            part.unlink(missing_ok=True)  # Cancel: nothing half-downloaded is kept
            raise
        if digest.hexdigest() != sha256:
            part.unlink(missing_ok=True)
            raise AppError("IMAGE_SETUP_FAILED", reason="checksum", file=label)
        part.replace(dest)

    async def _run(self, key: str) -> None:
        try:
            async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
                if not engine_installed(self.data_dir):
                    zip_path = root(self.data_dir) / "engine" / f"{ENGINE['tag']}.zip"
                    await self._fetch(client, ENGINE["url"], ENGINE["sha256"], zip_path, "stable-diffusion.cpp")
                    tmp = engine_dir(self.data_dir).with_suffix(".tmp")
                    shutil.rmtree(tmp, ignore_errors=True)
                    safe_extract(zip_path, tmp)
                    if not (tmp / ENGINE["exe"]).is_file():
                        raise AppError("IMAGE_SETUP_FAILED", reason="no_program")
                    tmp.replace(engine_dir(self.data_dir))
                    zip_path.unlink(missing_ok=True)
                m = MODELS[key]
                await self._fetch(client, m["url"], m["sha256"], model_path(self.data_dir, key), m["name"])
            self.progress["state"] = "done"
        except asyncio.CancelledError:
            shutil.rmtree(engine_dir(self.data_dir).with_suffix(".tmp"), ignore_errors=True)
            self.progress = {"state": "idle", "file": "", "bytes": 0, "total": 0, "error": None}
        except AppError as e:
            self.progress.update(state="failed", error=e.body()["error"])
        except (httpx.HTTPError, OSError, zipfile.BadZipFile) as e:
            log.warning("Image setup failed", exc_info=True)
            err = {"code": "IMAGE_SETUP_FAILED", "params": {"reason": "download_network", "detail": str(e)[:200]}}
            self.progress.update(state="failed", error=err)

    def cancel(self) -> None:
        """Stop the download; the file being downloaded is deleted, finished ones are kept."""
        if self._task and not self._task.done():
            self._task.cancel()

    def remove(self) -> None:
        if self._task and not self._task.done():
            raise AppError("IMAGE_SETUP_BUSY", 409)
        shutil.rmtree(root(self.data_dir), ignore_errors=True)
        self.progress = {"state": "idle", "file": "", "bytes": 0, "total": 0, "error": None}


def command(
    data_dir: Path,
    key: str,
    prompt: str,
    negative: str,
    size: int,
    steps: int,
    seed: int,
    out: Path,
    init: Path | None = None,
    strength: float = 0.6,
) -> list[str]:
    m = MODELS[key]
    # Phase 13: an edit starts from the earlier picture (image to image); strength is how much changes
    start = ["--init-img", str(init), "--strength", str(strength)] if init else []
    return [
        str(engine_dir(data_dir) / ENGINE["exe"]),
        "--model", str(model_path(data_dir, key)),
        "--prompt", prompt,
        "--negative-prompt", negative,
        "--output", str(out),
        "--width", str(size),
        "--height", str(size),
        "--steps", str(steps or m["steps"]),
        "--cfg-scale", str(m["cfg"]),
        "--seed", str(seed),
        "--type", "f16",
        *start,
        *m["extra"],
    ]  # fmt: skip


async def generate(
    data_dir: Path,
    key: str,
    prompt: str,
    negative: str,
    size: int,
    steps: int,
    seed: int,
    init: Path | None = None,
    strength: float = 0.6,
) -> bytes:
    """The PNG bytes of one picture; IMAGE_* errors otherwise."""
    if not engine_installed(data_dir) or key not in installed_models(data_dir):
        raise AppError("IMAGE_NOT_INSTALLED", 409)
    out = root(data_dir) / "out" / f"{hashlib.sha256(f'{prompt}{seed}{size}'.encode()).hexdigest()[:16]}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = await asyncio.create_subprocess_exec(
        *command(data_dir, key, prompt, negative, size, steps, seed, out, init, strength),
        cwd=str(engine_dir(data_dir)),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        creationflags=flags,
    )
    try:
        _, err = await asyncio.wait_for(proc.communicate(), RUN_SECONDS)
    except TimeoutError as e:
        proc.kill()
        raise AppError("IMAGE_FAILED", reason="image_timeout", seconds=RUN_SECONDS) from e
    except asyncio.CancelledError:
        proc.kill()
        raise
    if proc.returncode != 0 or not out.is_file():
        tail = (err or b"").decode("utf-8", errors="replace").strip().splitlines()[-1:] or [""]
        raise AppError("IMAGE_FAILED", reason="image_program", detail=tail[0][:200])
    data = out.read_bytes()
    out.unlink(missing_ok=True)
    return data
