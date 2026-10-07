"""Speech recognition with faster-whisper.

- Lazy: the model loads on the first request and unloads after the idle time.
- GPU first (CUDA, int8_float16), CPU (int8) when the GPU is missing, has too little free VRAM,
  or fails, both at load time and at run time (the failed request is retried once on CPU).
- One request at a time (a lock), voice activity detection on.
- An explicit language (lo/th/en) is always passed when the user picked one: auto-detect
  confuses Lao and Thai.
"""

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..errors import AppError
from . import deps
from .models import is_downloaded, model_dir

log = logging.getLogger(__name__)

LANGUAGES = ("auto", "lo", "th", "en")
# Segments Whisper itself rates this likely to be non-speech are dropped. Kept high on purpose:
# low-confidence Lao must not be thrown away.
NO_SPEECH_DROP = 0.8
# Whisper has little Lao training data and often writes Lao speech in Thai script, even with
# language="lo". A short prompt written in Lao script steers it to Lao letters.
SCRIPT_PROMPTS = {"lo": "ສະບາຍດີ. ນີ້ແມ່ນການສົນທະນາເປັນພາສາລາວ."}
# Rough VRAM needed with int8_float16, in MB, with a safety margin. These are estimates, not
# measurements; the measured value is reported after loading.
VRAM_NEEDED_MB = {"tiny": 600, "base": 800, "small": 1500, "medium": 2800, "large-v3": 4500}


def _default_loader(path: str, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(path, device=device, compute_type=compute_type)


class WhisperService:
    def __init__(
        self,
        models_root: Path,
        size: Callable[[], str],
        free_vram_bytes: Callable[[], int | None],
        loader: Callable[[str, str, str], Any] | None = None,
    ):
        self.models_root = models_root
        self._size = size
        self._free_vram = free_vram_bytes
        self._loader = loader or _default_loader
        self._lock = threading.Lock()
        self.model: Any = None
        self.loaded_size: str | None = None
        self.device: str | None = None
        self.fallback_reason: str | None = None
        self.vram_used_mb: int | None = None
        self.last_used: float | None = None
        self._cuda_broken = False  # set when CUDA failed; stays on CPU until the app restarts

    # -- loading -----------------------------------------------------------------------------

    def _load(self, size: str) -> None:
        path = model_dir(self.models_root, "whisper", size)
        if not is_downloaded(path):
            raise AppError("VOICE_MODEL_MISSING", 409, kind="whisper", size=size)
        if self._loader is _default_loader:
            deps.require(*deps.STT_MODULES)

        self.fallback_reason = None
        self.vram_used_mb = None
        if self._cuda_broken:
            self.fallback_reason = "CUDA_FAILED"
        else:
            free = self._free_vram()
            need = VRAM_NEEDED_MB.get(size, 4500) * 1024**2
            if free is None:
                self.fallback_reason = "NO_NVIDIA_GPU"
            elif free < need:
                self.fallback_reason = "VRAM_LOW"
            else:
                try:
                    self.model = self._loader(str(path), "cuda", "int8_float16")
                    self.device, self.loaded_size = "cuda", size
                    after = self._free_vram()
                    if after is not None:
                        self.vram_used_mb = max(0, (free - after) // 1024**2)
                    log.info("Whisper %s loaded on GPU (about %s MB VRAM)", size, self.vram_used_mb)
                    return
                except Exception as e:
                    log.warning("Whisper %s could not load on GPU, using CPU: %s", size, e)
                    self._cuda_broken = True
                    self.fallback_reason = "CUDA_FAILED"
        self.model = self._loader(str(path), "cpu", "int8")
        self.device, self.loaded_size = "cpu", size
        log.info("Whisper %s loaded on CPU (%s)", size, self.fallback_reason)

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        if self.model is not None:
            log.info("Unloading Whisper %s from %s", self.loaded_size, self.device)
        self.model = None
        self.loaded_size = self.device = None
        self.vram_used_mb = None

    # -- use ---------------------------------------------------------------------------------

    def transcribe(self, audio_path: str, language: str) -> dict:
        if language not in LANGUAGES:
            raise AppError("INVALID_SETTING", key="voice.language")
        lang = None if language == "auto" else language
        with self._lock:
            for attempt in (1, 2):
                size = self._size()
                if self.model is None or self.loaded_size != size:
                    self._unload_locked()
                    self._load(size)
                try:
                    segments, info = self.model.transcribe(
                        audio_path,
                        language=lang,
                        vad_filter=True,
                        beam_size=5,
                        initial_prompt=SCRIPT_PROMPTS.get(language),
                    )
                    # Segments are generated lazily: decoding errors surface while iterating.
                    # Whisper invents words for noise ("thank you"); drop what it rates as no speech.
                    text = " ".join(
                        s.text.strip() for s in segments if getattr(s, "no_speech_prob", 0.0) < NO_SPEECH_DROP
                    ).strip()
                    self.last_used = time.monotonic()
                    return {"text": text, "language": getattr(info, "language", lang), "device": self.device}
                except AppError:
                    raise
                except Exception as e:
                    if self.device == "cuda" and attempt == 1:
                        log.warning("Whisper failed on GPU, retrying on CPU: %s", e)
                        self._cuda_broken = True
                        self._unload_locked()
                        continue
                    log.exception("Transcription failed")
                    raise AppError("TRANSCRIBE_FAILED", 500, detail=str(e)[:300]) from e
        raise AppError("TRANSCRIBE_FAILED", 500)

    def unload_if_idle(self, idle_seconds: float) -> bool:
        # Never wait for the lock: if a transcription is running, the model is not idle.
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self.model is None or self.last_used is None or idle_seconds <= 0:
                return False
            if time.monotonic() - self.last_used < idle_seconds:
                return False
            self._unload_locked()
            return True
        finally:
            self._lock.release()

    def status(self) -> dict:
        size = self._size()
        return {
            "status": "ok",
            "installed": deps.missing(*deps.STT_MODULES) is None,
            "size": size,
            "downloaded": is_downloaded(model_dir(self.models_root, "whisper", size)),
            "loaded": self.model is not None,
            "device": self.device,
            "fallback_reason": self.fallback_reason,
            "vram_used_mb": self.vram_used_mb,
        }
