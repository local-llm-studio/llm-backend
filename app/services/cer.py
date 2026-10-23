"""CER on the user's own recordings (Phase 17 item 137).

Voice Studio's accepted takes are audio with the exact text that was read. A test transcribes each
with a chosen speech model and compares: character error rate = edits (insertions, deletions,
substitutions) / characters of the text. Both texts get the Lao normalization of item 138 first,
then lower case, and spaces and punctuation are removed: Lao has no spaces between words, so where
a model puts spaces is not an error, and word error rate would say little. One test at a time
(it uses the speech model); results are kept in the database.
"""

import asyncio
import json
import logging
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from training.lao_text import normalize

from ..errors import AppError
from ..models import CerRun, Voice, VoiceTake, now

log = logging.getLogger(__name__)

MAX_TAKES = 200


def clean(text: str) -> str:
    text = normalize(text).lower()
    return "".join(ch for ch in text if unicodedata.category(ch)[0] not in ("P", "Z", "C"))


def edits(a: str, b: str) -> int:
    """Levenshtein distance by characters."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, heard: str) -> tuple[float, int, int]:
    """(CER, edits, reference characters) after clean(); an empty reference counts nothing."""
    ref, hyp = clean(reference), clean(heard)
    if not ref:
        return 0.0, 0, 0
    n = edits(ref, hyp)
    return n / len(ref), n, len(ref)


def takes_for(session: Session, voice: Voice, language: str | None) -> list[VoiceTake]:
    q = select(VoiceTake).where(VoiceTake.voice_id == voice.id, VoiceTake.review_status == "accepted")
    rows = [t for t in session.exec(q) if t.text.strip() and (not language or t.language == language)]
    return sorted(rows, key=lambda t: t.created_at)[:MAX_TAKES]


def run_dict(r: CerRun) -> dict[str, Any]:
    return {
        "id": r.id,
        "voice_id": r.voice_id,
        "model": r.model,
        "language": r.language,
        "status": r.status,
        "cer": r.cer,
        "takes": r.takes,
        "seconds": r.seconds,
        "device": r.device,
        "error": r.error,
        "results": json.loads(r.results_json or "[]"),
        "created_at": r.created_at.isoformat(),
    }


@dataclass
class CerProgress:
    run_id: str
    voice_id: str
    total: int
    done: int = 0
    started_at: str = field(default_factory=lambda: now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CerRunner:
    def __init__(self, engine_factory, whisper) -> None:  # noqa: ANN001
        self._engine = engine_factory
        self._whisper = whisper
        self.progress: CerProgress | None = None
        self._task: asyncio.Task | None = None

    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self, session: Session, data_dir: Path, voice: Voice, model: str, language: str | None) -> CerRun:
        from . import voices as vs

        if self.busy():
            raise AppError("CER_BUSY", 409)
        takes = takes_for(session, voice, language)
        if not takes:
            raise AppError("CER_NO_TAKES", 409)
        run = CerRun(voice_id=voice.id, model=model, language=language or "", takes=len(takes))
        session.add(run)
        session.commit()
        session.refresh(run)
        files = [(t.id, t.text, t.language, str(vs.file_in(data_dir, voice, t.audio_path))) for t in takes]
        self.progress = CerProgress(run.id, voice.id, len(files))
        self._task = asyncio.create_task(self._run(run.id, model, files))
        return run

    def cancel(self) -> None:
        if self.busy() and self._task:
            self._task.cancel()

    async def _run(self, run_id: str, model: str, files: list[tuple[str, str, str, str]]) -> None:
        results: list[dict[str, Any]] = []
        total_edits = total_chars = 0
        started, device, status, error = time.monotonic(), None, "done", None
        try:
            for take_id, text, language, path in files:
                t0 = time.monotonic()
                out = await asyncio.to_thread(self._whisper.transcribe, path, language, model)
                rate, n, chars = cer(text, out.get("text", ""))
                device = out.get("device") or device
                total_edits, total_chars = total_edits + n, total_chars + chars
                results.append({"take_id": take_id, "text": text, "heard": out.get("text", ""), "cer": round(rate, 4),
                                "seconds": round(time.monotonic() - t0, 2)})  # fmt: skip
                if self.progress:
                    self.progress.done += 1
        except asyncio.CancelledError:
            status = "cancelled"
        except AppError as e:
            status, error = "failed", e.code
        except Exception as e:  # noqa: BLE001 - shown as failed, logged in full
            log.exception("CER test failed")
            status, error = "failed", "TRANSCRIBE_FAILED"
            del e
        finally:
            with Session(self._engine()) as s:
                run = s.get(CerRun, run_id)
                if run:
                    run.status, run.error, run.device = status, error, device
                    run.results_json = json.dumps(results, ensure_ascii=False)
                    # over all characters, so a long sentence counts more than a short one
                    run.cer = round(total_edits / total_chars, 4) if total_chars else None
                    run.seconds = round(time.monotonic() - started, 1)
                    s.add(run)
                    s.commit()
            self.progress = None
