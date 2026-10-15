"""Lao text-to-speech with Meta MMS-TTS (facebook/mms-tts-lao, a VITS model via transformers).

Thai and English are spoken by the browser (SpeechSynthesis); only Lao comes here.
Runs on CPU so the GPU stays free for the chat model. Text is split into ~200-character chunks,
synthesized one by one and joined into a single 16-bit mono WAV.
"""

import io
import logging
import re
import threading
import time
import unicodedata
import wave
from collections.abc import Callable, Sequence
from pathlib import Path

from ..errors import AppError
from . import deps
from .models import is_downloaded, model_dir

log = logging.getLogger(__name__)

CHUNK_CHARS = 200
MAX_TEXT_CHARS = 5000
PAUSE_SECONDS = 0.15
# Split points: whitespace and sentence punctuation (Latin, Thai/Lao ellipsis ຯ, ellipsis …).
_SPLIT = re.compile(r"(\s+|[.!?,;:ຯ…]+)")


def prepare_text(text: str) -> str:
    """Text the model can say. Its vocabulary (51 characters) lacks the precomposed letters ຳ ໜ ໝ,
    and the tokenizer silently drops what it does not know, so whole syllables went missing
    (measured: "ໜຶ່ງ ໝາ" 0.43 s of speech, 1.20 s after). NFKC splits them into letters it has:
    ຳ -> ໍ + າ, ໜ -> ຫ + ນ, ໝ -> ຫ + ມ. Numbers become Lao words (lao_numbers; an AI draft a Lao
    reader must check). Still dropped: ໆ (repeating the word needs Lao word boundaries) and Latin."""
    from .lao_numbers import numbers_to_words

    return " ".join(unicodedata.normalize("NFKC", numbers_to_words(text)).split())


def chunk_text(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Greedy chunks of at most `limit` characters, cut at spaces or punctuation when possible.

    Lao is written without spaces between words, so a long run is cut hard at `limit`.
    """
    chunks: list[str] = []
    current = ""
    for piece in _SPLIT.split(text):
        if not piece:
            continue
        while len(piece) > limit:  # one run longer than a chunk: hard split
            if current.strip():
                chunks.append(current.strip())
            current = ""
            chunks.append(piece[:limit])
            piece = piece[limit:]
        if len(current) + len(piece) > limit:
            if current.strip():
                chunks.append(current.strip())
            current = piece
        else:
            current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def to_wav(samples: Sequence[float], rate: int) -> bytes:
    """Float samples in [-1, 1] to 16-bit mono WAV bytes."""
    import array

    pcm = array.array("h", (int(max(-1.0, min(1.0, s)) * 32767) for s in samples))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


Synth = Callable[[str, float], Sequence[float]]  # (text, speed: 1.0 = normal)


def _default_loader(path: Path) -> tuple[Synth, int]:
    import torch
    from transformers import AutoTokenizer, VitsModel

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = VitsModel.from_pretrained(path, local_files_only=True)
    model.eval()
    romanize: Callable[[str], str] | None = None
    if getattr(tokenizer, "is_uroman", False):
        # This tokenizer expects romanized text. Without the uroman package, say so clearly.
        try:
            import uroman

            ur = uroman.Uroman()
            romanize = ur.romanize_string
        except ImportError as e:
            raise AppError("TTS_UROMAN_REQUIRED", 501, command="pip install uroman") from e

    def synth(text: str, speed: float = 1.0) -> Sequence[float]:
        if romanize:
            text = romanize(text)
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():  # VITS: speaking_rate > 1 is faster (transformers VitsModel.forward)
            return model(**inputs, speaking_rate=speed).waveform[0].numpy().tolist()

    return synth, int(model.config.sampling_rate)


class LaoTTS:
    def __init__(self, models_root: Path, loader: Callable[[Path], tuple[Synth, int]] | None = None):
        self.models_root = models_root
        self._loader = loader or _default_loader
        self._lock = threading.Lock()
        self._synth: Synth | None = None
        self._rate = 16000
        self.last_used: float | None = None

    def _load(self) -> None:
        path = model_dir(self.models_root, "tts")
        if not is_downloaded(path):
            raise AppError("VOICE_MODEL_MISSING", 409, kind="tts", size=None)
        if self._loader is _default_loader:
            deps.require(*deps.TTS_MODULES)
        self._synth, self._rate = self._loader(path)
        log.info("Lao TTS loaded on CPU")

    def speak(self, text: str, speed: float = 1.0) -> bytes:
        text = prepare_text(text)[:MAX_TEXT_CHARS]
        if not text:
            raise AppError("TTS_EMPTY")
        with self._lock:
            if self._synth is None:
                self._load()
            samples: list[float] = []
            pause = [0.0] * int(self._rate * PAUSE_SECONDS)
            try:
                for i, chunk in enumerate(chunk_text(text)):
                    if i:
                        samples.extend(pause)
                    samples.extend(self._synth(chunk, speed))  # type: ignore[misc]
            except AppError:
                raise
            except Exception as e:
                log.exception("Lao TTS failed")
                raise AppError("TTS_FAILED", 500, detail=str(e)[:300]) from e
            self.last_used = time.monotonic()
            return to_wav(samples, self._rate)

    def unload_if_idle(self, idle_seconds: float) -> bool:
        # Never wait for the lock: if speech is being made, the model is not idle.
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._synth is None or self.last_used is None or idle_seconds <= 0:
                return False
            if time.monotonic() - self.last_used < idle_seconds:
                return False
            self._synth = None
            log.info("Lao TTS unloaded after idle time")
            return True
        finally:
            self._lock.release()

    def status(self) -> dict:
        return {
            "installed": deps.missing(*deps.TTS_MODULES) is None,
            "downloaded": is_downloaded(model_dir(self.models_root, "tts")),
            "loaded": self._synth is not None,
            "device": "cpu" if self._synth is not None else None,
        }
