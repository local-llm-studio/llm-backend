"""Voice Studio engines (V5/V7): speech in a person's own voice from a reference clip.

Each engine lives in its own virtual environment under DATA_DIR/voice-lab/ (installed by the V1
experiment, docs/VOICE_EXPERIMENT.md). The app runs `voice_lab.worker` with that environment's
Python and keeps it loaded between requests; it is stopped after the idle time set for voice.
Only fixed arguments are passed (no shell); texts go over stdin as JSON.
"""

import json
import logging
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import AppError

log = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[2]
LOAD_TIMEOUT_S = 600  # first load can read gigabytes from disk
SPEAK_TIMEOUT_S = 300


@dataclass(frozen=True)
class EngineSpec:
    name: str
    venv: str  # under DATA_DIR/voice-lab/envs
    model: str  # under DATA_DIR/voice-lab/models
    extra: tuple[tuple[str, str], ...] = ()  # (flag, path under DATA_DIR/voice-lab)
    license_note: str = ""
    # reference length its documentation asks for, if any (seconds)
    ref_min_s: float | None = None
    ref_max_s: float | None = None
    needs_ref_text: bool = False
    # files that must be complete in the model folder (a download in progress has only some)
    files: tuple[str, ...] = ()


ENGINES: dict[str, EngineSpec] = {
    "omnivoice": EngineSpec(
        "omnivoice",
        ".venv-omnivoice",
        "OmniVoice",
        license_note="k2-fsa/OmniVoice: code Apache-2.0, pre-trained model CC-BY-NC (non-commercial)",
        ref_min_s=3.0,
        ref_max_s=10.0,
        needs_ref_text=True,
        files=("config.json", "model.safetensors", "audio_tokenizer/model.safetensors"),
    ),
    "sebridge": EngineSpec(
        "sebridge",
        ".venv-cosyvoice",
        "CosyVoice2-0.5B",
        extra=(("--checkpoint", "models/SE-Bridge-TTS/lao_tts.pt"), ("--cosyvoice-repo", "envs/CosyVoice")),
        license_note="isabeth/SE-Bridge-TTS: license 'other' (terms not published); CosyVoice2-0.5B: Apache-2.0",
        files=("cosyvoice2.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx", "speech_tokenizer_v2.onnx"),
    ),
}


def lab_dir(data_dir: Path) -> Path:
    return data_dir / "voice-lab"


def python_of(data_dir: Path, spec: EngineSpec) -> Path:
    return lab_dir(data_dir) / "envs" / spec.venv / "Scripts" / "python.exe"


def installed(data_dir: Path, spec: EngineSpec) -> dict[str, Any]:
    lab = lab_dir(data_dir)
    model = lab / "models" / spec.model
    downloading = (model / ".cache").is_dir() and any((model / ".cache").rglob("*.incomplete"))
    parts = {
        "python": python_of(data_dir, spec).is_file(),
        "model": model.is_dir() and not downloading and all((model / f).is_file() for f in spec.files),
        **{flag.strip("-"): (lab / rel).exists() for flag, rel in spec.extra},
    }
    return {"installed": all(parts.values()), "parts": parts}


class EngineWorker:
    """One running engine process."""

    def __init__(self, data_dir: Path, spec: EngineSpec, device: str = "cuda:0", popen=subprocess.Popen):  # noqa: ANN001
        self.data_dir, self.spec, self.device = data_dir, spec, device
        self._popen = popen
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.last_used: float | None = None
        self.load_seconds: float | None = None

    def _command(self) -> list[str]:
        lab = lab_dir(self.data_dir)
        cmd = [str(python_of(self.data_dir, self.spec)), "-m", "voice_lab.worker", "--engine", self.spec.name]
        cmd += ["--model", str(lab / "models" / self.spec.model), "--device", self.device]
        for flag, rel in self.spec.extra:
            cmd += [flag, str(lab / rel)]
        return cmd

    def _read(self, want: str, timeout: float) -> dict[str, Any]:
        """The next JSON answer with `want` in it; other output (library prints) is skipped."""
        assert self.proc and self.proc.stdout
        end = time.monotonic() + timeout
        result: dict[str, Any] = {}

        def reader() -> None:
            for line in self.proc.stdout:  # type: ignore[union-attr]
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and want in obj:
                    result.update(obj)
                    return

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t.join(max(0.0, end - time.monotonic()))
        if t.is_alive() or not result:
            self.stop()
            raise AppError(
                "VOICE_ENGINE_FAILED",
                504 if t.is_alive() else 500,
                engine=self.spec.name,
                reason="timeout" if t.is_alive() else "exited",
            )
        return result

    def _start(self) -> None:
        if not installed(self.data_dir, self.spec)["installed"]:
            raise AppError("VOICE_ENGINE_UNSUPPORTED", 409, engine=self.spec.name, reason="not_installed")
        t0 = time.monotonic()
        log_path = lab_dir(self.data_dir) / f"{self.spec.name}-worker.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = log_path.open("a", encoding="utf-8")  # the engine's own messages, for diagnosis
        self.proc = self._popen(
            self._command(),
            cwd=str(BACKEND_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            encoding="utf-8",
            env=None,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        ready = self._read("ready", LOAD_TIMEOUT_S)
        if not ready.get("ready"):
            self.stop()
            raise AppError("VOICE_ENGINE_FAILED", 500, engine=self.spec.name, reason=str(ready.get("error", ""))[:300])
        self.load_seconds = round(time.monotonic() - t0, 1)

    def speak(
        self, text: str, ref: Path, ref_text: str, language: str, out: Path, speed: float = 1.0
    ) -> dict[str, Any]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            rid = uuid.uuid4().hex
            req = {
                "id": rid,
                "text": text,
                "ref": str(ref),
                "ref_text": ref_text,
                "language": language,
                "out": str(out),
                "speed": speed,
            }
            assert self.proc and self.proc.stdin
            self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            answer = self._read("id", SPEAK_TIMEOUT_S)
            self.last_used = time.monotonic()
            if not answer.get("ok"):
                raise AppError(
                    "VOICE_ENGINE_FAILED", 500, engine=self.spec.name, reason=str(answer.get("error", ""))[:300]
                )
            return answer

    def stop(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
            self.proc = None
        if getattr(self, "_log", None) is not None:
            self._log.close()
            self._log = None

    def unload_if_idle(self, idle_seconds: float) -> bool:
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if self.proc is None or self.last_used is None or idle_seconds <= 0:
                return False
            if time.monotonic() - self.last_used < idle_seconds:
                return False
            self.stop()
            return True
        finally:
            self.lock.release()


class Engines:
    """The engines of this app: started on first use, one process each."""

    def __init__(self, data_dir: Path, popen=subprocess.Popen, device=None):  # noqa: ANN001
        self.data_dir = data_dir
        self._popen = popen
        self._device = device or (lambda: "auto")  # the setting voice.device: auto | gpu | cpu
        self.workers: dict[str, EngineWorker] = {}

    def get(self, name: str) -> EngineWorker:
        spec = ENGINES.get(name)
        if spec is None:
            raise AppError("VOICE_ENGINE_UNSUPPORTED", 400, engine=name, reason="unknown")
        device = "cpu" if self._device() == "cpu" else "cuda:0"
        worker = self.workers.get(name)
        if worker and worker.device != device:  # the setting changed: start it again there
            worker.stop()
            worker = None
        if worker is None:
            worker = self.workers[name] = EngineWorker(self.data_dir, spec, device=device, popen=self._popen)
        return worker

    def status(self) -> dict[str, Any]:
        return {
            name: {
                **installed(self.data_dir, spec),
                "loaded": bool(self.workers.get(name) and self.workers[name].proc),
                "license_note": spec.license_note,
                "ref_min_s": spec.ref_min_s,
                "ref_max_s": spec.ref_max_s,
            }
            for name, spec in ENGINES.items()
        }

    def unload_if_idle(self, idle_seconds: float) -> bool:
        return any([w.unload_if_idle(idle_seconds) for w in self.workers.values()])

    def shutdown(self) -> None:
        for w in self.workers.values():
            w.stop()
