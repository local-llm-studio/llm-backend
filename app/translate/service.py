"""The translator: MADLAD-400 through CTranslate2, loaded on first use and freed when idle.

MADLAD picks the target language from a "<2xx>" prefix (e.g. "<2en>"). Long text is split at
paragraphs and sentence ends so each piece stays well under the model's input length.
"""

import logging
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..errors import AppError
from ..voice.models import is_downloaded, model_dir
from . import deps

log = logging.getLogger(__name__)

LANGS = ("lo", "th", "en")
MAX_PIECE_CHARS = 400
MAX_TEXT_CHARS = 20_000
LAO = re.compile(r"[຀-໿]")


def is_lao(text: str) -> bool:
    """True when Lao letters make up a good part of the text."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if LAO.match(c)) / len(letters) >= 0.3


def pieces(text: str) -> list[str]:
    """Paragraphs, and long paragraphs split after sentence ends, each at most MAX_PIECE_CHARS."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        while len(para) > MAX_PIECE_CHARS:
            cut = max(para.rfind(sep, 0, MAX_PIECE_CHARS) for sep in (". ", "? ", "! ", "。", "\n", " "))
            cut = cut + 1 if cut > 0 else MAX_PIECE_CHARS
            out.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            out.append(para)
    return out


def _default_loader(path: str) -> tuple[Any, Any, str]:
    import ctranslate2
    import sentencepiece

    sp = sentencepiece.SentencePieceProcessor(model_file=str(Path(path) / "spiece.model"))
    # The GPU is usually busy with the chat model, so the CPU is the safe default.
    try:
        if ctranslate2.get_cuda_device_count() > 0:
            return ctranslate2.Translator(path, device="cuda", compute_type="int8_float16"), sp, "cuda"
    except Exception as e:  # no CUDA libraries, not enough VRAM…
        log.info("Translation on GPU not possible (%s); using the CPU", e)
    return ctranslate2.Translator(path, device="cpu", compute_type="int8"), sp, "cpu"


class Translator:
    def __init__(self, models_root: Path, loader: Callable[[str], tuple[Any, Any, str]] | None = None):
        self.path = model_dir(models_root, "translate")
        self._loader = loader or _default_loader
        self._lock = threading.Lock()
        self._model: Any = None
        self._sp: Any = None
        self.device: str | None = None
        self._last_used = 0.0

    def status(self) -> dict:
        return {
            "installed": deps.missing() is None,
            "missing_module": deps.missing(),
            "install_command": deps.INSTALL_COMMAND,
            "downloaded": is_downloaded(self.path),
            "loaded": self._model is not None,
            "device": self.device,
        }

    def _ensure(self) -> None:
        if self._model is not None:
            return
        if self._loader is _default_loader:
            deps.require()
        if not is_downloaded(self.path):
            raise AppError("TRANSLATE_MODEL_MISSING", 409)
        self._model, self._sp, self.device = self._loader(str(self.path))

    def translate(self, text: str, target: str) -> str:
        """Blocking; call it in a worker thread."""
        if target not in LANGS:
            raise AppError("INVALID_PARAM", key="pivot_lang")
        text = text[:MAX_TEXT_CHARS]
        with self._lock:
            self._ensure()
            self._last_used = time.monotonic()
            parts = pieces(text)
            if not parts:
                return ""
            batch = [self._sp.encode(f"<2{target}> {p}", out_type=str) for p in parts]
            try:
                results = self._model.translate_batch(batch, max_decoding_length=512, beam_size=2)
            except Exception as e:
                raise AppError("TRANSLATE_FAILED", 500, detail=str(e)[:200]) from e
            return "\n\n".join(self._sp.decode(r.hypotheses[0]) for r in results)

    def unload_if_idle(self, seconds: float) -> bool:
        with self._lock:
            if self._model is not None and time.monotonic() - self._last_used > seconds:
                self._model = self._sp = None
                self.device = None
                return True
        return False
