"""A smaller copy of a trained My AI model: llama-quantize turns an exported GGUF (e.g. F16) into
Q4_K_M, Q5_K_M or Q8_0, so it fits a small graphics card and answers faster.

The copy is a new export next to the original: <run>-<quant> with its own version.json, SHA-256
and size; the original file and its version stay as they are (chats that use it keep working).
One copy at a time, in the background; llama-quantize runs with an argument list (no shell).
"""

import asyncio
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..errors import AppError
from ..llama_release import ENGINE
from . import llama_server
from . import myai as myai_service
from . import training as training_service

log = logging.getLogger(__name__)

QUANTS = {"q4_k_m": "Q4_K_M", "q5_k_m": "Q5_K_M", "q8_0": "Q8_0"}
NAMES = ("llama-quantize.exe", "llama-quantize")
RUN_SECONDS = 2 * 60 * 60
SUFFIX = re.compile(r"-(f32|f16|bf16|q\d\w*)$", re.IGNORECASE)


def quantize_program(data_dir: Path) -> Path | None:
    """llama-quantize from the built-in engine, else from the GGUF export tools."""
    folders = [llama_server.engine_dir(data_dir), training_service.llama_cpp_folder() / "bin"]
    for folder in folders:
        for name in NAMES:
            if (folder / name).is_file():
                return folder / name
    return None


def copy_name(gguf: Path, quant: str) -> Path:
    """eco-run-002-F16.gguf -> eco-run-002-Q4_K_M.gguf (next to the original)."""
    return gguf.with_name(f"{SUFFIX.sub('', gguf.stem)}-{QUANTS[quant]}.gguf")


class QuantizeJobs:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self._task: asyncio.Task | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self.state: dict[str, Any] = {"state": "idle"}

    def status(self) -> dict[str, Any]:
        return dict(self.state)

    def start(self, profile: Any, run: str, quant: str, register) -> dict[str, Any]:
        """`register(new_run)` makes the copy a version (async; may fail: it stays an export)."""
        if quant not in QUANTS:
            raise AppError("INVALID_SETTING", key="quant")
        if self._task and not self._task.done():
            raise AppError("QUANTIZE_BUSY", 409)
        exe = quantize_program(self.data_dir)
        if exe is None:
            raise AppError("LLAMA_NOT_INSTALLED", 409)
        try:
            record_path = myai_service.file_in(profile, f"versions/{run}/version.json")
            record = json.loads(record_path.read_text(encoding="utf-8"))
            source = myai_service.file_in(profile, str(record.get("file") or ""))
        except (OSError, ValueError) as e:
            raise AppError("MYAI_VERSION_INVALID", 404, run=run) from e
        if source.suffix.lower() != ".gguf" or not source.is_file():
            raise AppError("MYAI_FILE_MISSING", 409, file=source.name)
        if str(record.get("quantization") or "").lower() == quant:
            raise AppError("QUANTIZE_SAME", 409, quant=QUANTS[quant])
        new_run = f"{run}-{quant}"[:64]
        target = copy_name(source, quant)
        if target == source:  # the name says another size than the record: keep the whole name
            target = source.with_name(f"{source.stem}-{QUANTS[quant]}.gguf")
        if target.exists():  # never write over a file
            raise AppError("QUANTIZE_EXISTS", 409, file=target.name)
        self.state = {"state": "running", "ai_id": profile.id, "run": run, "quant": quant, "new_run": new_run}
        self._task = asyncio.create_task(self._run(profile, record, exe, source, target, new_run, quant, register))
        return self.status()

    async def _run(self, profile, record, exe, source, target, new_run, quant, register) -> None:
        part = target.with_suffix(".gguf.part")
        try:
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            self._proc = await asyncio.create_subprocess_exec(
                str(exe), str(source), str(part), QUANTS[quant],
                cwd=str(exe.parent), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, creationflags=flags,
            )  # fmt: skip
            _, err = await asyncio.wait_for(self._proc.communicate(), RUN_SECONDS)
            if self._proc.returncode != 0 or not part.is_file():
                detail = err.decode("utf-8", "replace").strip()[-300:]
                raise AppError("QUANTIZE_FAILED", 502, detail=detail)
            part.replace(target)
            sha = await asyncio.to_thread(myai_service.sha256_file, target)
            folder = myai_service.file_in(profile, f"versions/{new_run}")
            folder.mkdir(parents=True, exist_ok=True)
            copy = {
                **record,
                "run": new_run,
                "file": target.relative_to(Path(profile.folder)).as_posix(),
                "sha256": sha,
                "bytes": target.stat().st_size,
                "quantization": quant,
                "from_run": record.get("run"),
                "deploy": {},  # the original's Ollama name is for the original file
                "llama_cpp": ENGINE["tag"],
            }
            (folder / "version.json").write_text(json.dumps(copy, ensure_ascii=False, indent=2), encoding="utf-8")
            try:
                await register(new_run)
                self.state.update(state="done", registered=True)
            except AppError as e:
                # e.g. LM Studio has not seen the new file yet: it stays an export, registered later
                self.state.update(state="done", registered=False, warning=e.code)
        except asyncio.CancelledError:
            self.state = {"state": "idle"}
        except TimeoutError:
            self.state.update(state="failed", error={"code": "QUANTIZE_FAILED", "params": {"detail": "timeout"}})
        except AppError as e:
            self.state.update(state="failed", error=e.body()["error"])
        except OSError as e:
            log.warning("Quantizing failed", exc_info=True)
            self.state.update(state="failed", error={"code": "QUANTIZE_FAILED", "params": {"detail": str(e)[:300]}})
        finally:
            if self._proc is not None and self._proc.returncode is None:
                self._proc.kill()
            self._proc = None
            part.unlink(missing_ok=True)

    def shutdown(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            self._proc.kill()
        if self._task and not self._task.done():
            self._task.cancel()
