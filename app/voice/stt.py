"""Speech recognition with faster-whisper.

- Lazy: the model loads on the first request and unloads after the idle time.
- GPU first (CUDA, int8_float16), CPU (int8) when the GPU is missing, has too little free VRAM,
  or fails, both at load time and at run time (the failed request is retried once on CPU).
- One request at a time (a lock), voice activity detection on.
- An explicit language (lo/th/en) is always passed when the user picked one: auto-detect
  confuses Lao and Thai.
- Phase 17: "lao-buzzasr" (BuzzASR/lao, Lao only) is in the Transformers format and runs through
  transformers the way its model card does: fp16 on the GPU when PyTorch sees one, else float32
  on the CPU (slow). Audio over 30 seconds is read in 30-second parts.
"""

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..errors import AppError
from . import deps
from .models import HF_WHISPER, is_downloaded, model_dir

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
VRAM_NEEDED_MB = {"tiny": 600, "base": 800, "small": 1500, "medium": 2800, "large-v3": 4500, "lao-buzzasr": 4000}
CHUNK_S = 30  # Whisper reads 30 seconds at a time
RATE = 16_000


class _Segment:
    def __init__(self, text: str):
        self.text, self.no_speech_prob = text, 0.0


class _Info:
    def __init__(self, language: str | None):
        self.language = language


class HFWhisper:
    """A Transformers Whisper model with faster-whisper's transcribe() shape (BuzzASR/lao)."""

    def __init__(self, path: str, device: str):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch, self.device = torch, device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        # the downloaded folder only: loading never contacts the network
        self.processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=self.dtype, local_files_only=True)
        # loaded on the CPU already: moving it there again is not needed (and fails for weights a
        # half-finished install left on the "meta" device)
        self.model = (model if device == "cpu" else model.to(device)).eval()

    def transcribe(self, audio_path: str, **_: Any) -> tuple[list[_Segment], _Info]:
        from faster_whisper.audio import decode_audio  # 16 kHz mono float32, any format PyAV reads

        audio = decode_audio(audio_path, sampling_rate=RATE)
        texts = []
        for start in range(0, len(audio), CHUNK_S * RATE):
            part = audio[start : start + CHUNK_S * RATE]
            if len(part) < RATE // 10:  # under 0.1 s: nothing to read
                continue
            feats = self.processor(part, sampling_rate=RATE, return_tensors="pt").input_features
            with self.torch.inference_mode():
                # the model card's settings; its language and task are in its generation config
                ids = self.model.generate(
                    feats.to(self.device, self.dtype), num_beams=1, no_repeat_ngram_size=3, repetition_penalty=1.2
                )
            texts.append(self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return [_Segment(" ".join(t for t in texts if t))], _Info("lo")


def _default_hf_loader(path: str, device: str) -> Any:
    return HFWhisper(path, device)


def _torch_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - not installed or broken: no GPU for transformers
        return False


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
        hf_loader: Callable[[str, str], Any] | None = None,
        torch_cuda: Callable[[], bool] | None = None,
        device: Callable[[], str] | None = None,
    ):
        self.models_root = models_root
        self._size = size
        self._free_vram = free_vram_bytes
        self._loader = loader or _default_loader
        self._hf_loader = hf_loader or _default_hf_loader
        self._torch_cuda = torch_cuda or _torch_cuda
        self._device = device or (lambda: "auto")  # the setting voice.device: auto | gpu | cpu
        self.loaded_choice: str | None = None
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
        hf = size in HF_WHISPER
        if hf and self._hf_loader is _default_hf_loader:
            deps.require(*deps.STT_MODULES, *deps.TTS_MODULES)  # transformers + torch, PyAV for the audio
        elif not hf and self._loader is _default_loader:
            deps.require(*deps.STT_MODULES)

        def load(device: str) -> Any:
            if hf:
                return self._hf_loader(str(path), device)
            return self._loader(str(path), device, "int8_float16" if device == "cuda" else "int8")

        self.fallback_reason = None
        self.vram_used_mb = None
        choice = self._device()
        self.loaded_choice = choice
        if choice == "cpu":
            self.fallback_reason = "CPU_CHOSEN"
        elif self._cuda_broken:
            self.fallback_reason = "CUDA_FAILED"
        elif hf and not self._torch_cuda():
            self.fallback_reason = "TORCH_CPU_ONLY"  # e.g. the voice extra's CPU build of PyTorch
        else:
            free = self._free_vram()
            need = VRAM_NEEDED_MB.get(size, 4500) * 1024**2
            if free is None:
                self.fallback_reason = "NO_NVIDIA_GPU"
            elif free < need and choice != "gpu":  # "gpu": try it even when it looks full
                self.fallback_reason = "VRAM_LOW"
            else:
                try:
                    self.model = load("cuda")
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
        self.model = load("cpu")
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

    def _pick_language(self, audio_path: str, allowed: tuple[str, ...]) -> str | None:
        """The most likely of `allowed` (e.g. lo, th, en): on a short sound Whisper's own guess is
        often a language nobody spoke (Chinese, Japanese). None when it cannot tell."""
        detect = getattr(self.model, "detect_language", None)
        if detect is None:
            return None
        try:
            from faster_whisper.audio import decode_audio

            _, _, probs = detect(audio=decode_audio(audio_path))
        except Exception as e:  # noqa: BLE001 - then the model guesses on its own, as before
            log.warning("Language detection failed: %s", e)
            return None
        scores = {code: p for code, p in probs if code in allowed}
        return max(scores, key=scores.get) if scores else None

    def transcribe(self, audio_path: str, language: str, size: str | None = None,
                   allowed: tuple[str, ...] | None = None) -> dict:  # fmt: skip
        """`size`: this model instead of the one in Settings (the CER test compares models).
        `allowed`: with "auto", only these languages may be detected (the wake phrase)."""
        if language not in LANGUAGES:
            raise AppError("INVALID_SETTING", key="voice.language")
        lang = None if language == "auto" else language
        with self._lock:
            for attempt in (1, 2):
                want = size or self._size()
                if self.model is None or self.loaded_size != want or self.loaded_choice != self._device():
                    self._unload_locked()
                    self._load(want)
                try:
                    use = lang or (self._pick_language(audio_path, allowed) if allowed else None)
                    segments, info = self.model.transcribe(
                        audio_path,
                        language=use,
                        vad_filter=True,
                        beam_size=5,
                        initial_prompt=SCRIPT_PROMPTS.get(use or language),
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
