"""Voice Studio V5-V7: voice models, the listening evaluation, and speaking with a voice.

V5  A "reference" voice model: an accepted take copied into the voice's models/<id>/ with its
    transcript and a manifest (engine, hash, license note). The original take is not touched.
V6  A blind listening session: held-out sentences spoken by the voice model and by the current
    Lao voice, labels hidden and order shuffled with a stored seed; raters score; the labels are
    shown only when the session is finished. A voice becomes "ready" only from an approved session.
V7  Speaking: a ready voice with consent, per chunk, cached by a hash of text, model and settings
    (a cache entry can never belong to another voice), with the current voice as fallback.
"""

import json
import random
import shutil
from pathlib import Path
from typing import Any

from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import Voice, VoiceEval, VoiceModel, VoiceTake, new_id, now
from ..voice.engines import ENGINES, Engines
from ..voice.wavinfo import read_wav, write_wav16
from . import voices as vs

MAX_SPEAK_CHARS = 2000
EVAL_MAX_ITEMS = 20
DIMENSIONS = ("intelligibility", "naturalness", "similarity", "pronunciation")
PAUSE_S = 0.15  # silence between chunks, as for the current Lao voice


# --- V5: voice models ---------------------------------------------------------------------


def model_dict(m: VoiceModel) -> dict[str, Any]:
    return {
        "id": m.id,
        "voice_id": m.voice_id,
        "engine": m.engine,
        "kind": m.kind,
        "artifact_path": m.artifact_path,
        "sha256": m.sha256,
        "license_note": m.license_note,
        "measured": json.loads(m.measured_json or "{}"),
        "created_at": m.created_at.isoformat(),
    }


def models_of(session: Session, voice_id: str) -> list[VoiceModel]:
    q = select(VoiceModel).where(VoiceModel.voice_id == voice_id).order_by(col(VoiceModel.created_at))
    return list(session.exec(q))


def create_reference(session: Session, data_dir: Path, voice: Voice, engine: str, take: VoiceTake) -> VoiceModel:
    vs.require_consent(voice)
    spec = ENGINES.get(engine)
    if spec is None:
        raise AppError("VOICE_ENGINE_UNSUPPORTED", 400, engine=engine, reason="unknown")
    if take.voice_id != voice.id or take.review_status != "accepted":
        raise AppError("VOICE_TAKE_NOT_ACCEPTED", 409)
    model = VoiceModel(voice_id=voice.id, engine=engine, kind="reference", artifact_path="", sha256="")
    folder = vs.file_in(data_dir, voice, f"models/{model.id}")
    folder.mkdir(parents=True, exist_ok=False)
    ref = folder / "reference.wav"
    shutil.copyfile(vs.file_in(data_dir, voice, take.audio_path), ref)
    (folder / "reference.txt").write_text(take.text + "\n", encoding="utf-8")
    seconds = take.duration_ms / 1000
    warnings = []
    if spec.ref_min_s is not None and seconds < spec.ref_min_s:
        warnings.append("REF_TOO_SHORT")
    if spec.ref_max_s is not None and seconds > spec.ref_max_s:
        warnings.append("REF_TOO_LONG")
    model.artifact_path = f"models/{model.id}/reference.wav"
    model.sha256 = _sha(ref)
    model.license_note = spec.license_note
    model.measured_json = json.dumps(
        {"reference_seconds": seconds, "take_id": take.id, "language": take.language, "warnings": warnings}
    )
    manifest = {
        "format": "local-llm-studio.voice-model/1",
        "id": model.id,
        "voice_id": voice.id,
        "engine": engine,
        "kind": "reference",
        "file": "reference.wav",
        "sha256": model.sha256,
        "transcript": take.text,
        "language": take.language,
        "license_note": spec.license_note,
        "source_take": take.id,
        "created_at": now().isoformat(),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    session.add(model)
    session.commit()
    return model


def _sha(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def delete_model(session: Session, data_dir: Path, voice: Voice, model: VoiceModel) -> None:
    folder = vs.file_in(data_dir, voice, f"models/{model.id}")
    if folder.is_dir():
        shutil.rmtree(folder)
    shutil.rmtree(vs.file_in(data_dir, voice, f"cache/{model.id}"), ignore_errors=True)
    session.delete(model)
    session.commit()


def reference_of(data_dir: Path, voice: Voice, model: VoiceModel) -> tuple[Path, str]:
    ref = vs.file_in(data_dir, voice, model.artifact_path)
    if not ref.is_file() or _sha(ref) != model.sha256:  # hash checked: the clip is what was approved
        raise AppError("VOICE_MODEL_INVALID", 409, model_id=model.id)
    text = (ref.parent / "reference.txt").read_text(encoding="utf-8").strip()
    return ref, text


# --- V7: speaking with a voice -------------------------------------------------------------


def _chunks(text: str) -> list[str]:
    from ..voice.tts import chunk_text

    return chunk_text(text)


def cache_key(model: VoiceModel, language: str, text: str, speed: float = 1.0) -> str:
    import hashlib

    # the model id and the reference's hash are in the key: one voice's audio is never served for
    # another; the speed too (left out at 1.0, so audio cached before the speed setting still counts)
    tail = "" if speed == 1.0 else f"\x1f{speed}"
    return hashlib.sha256(
        f"{model.id}\x1f{model.sha256}\x1f{model.engine}\x1f{language}\x1f{text}{tail}".encode()
    ).hexdigest()


def speak(
    data_dir: Path, engines: Engines, voice: Voice, model: VoiceModel, text: str, language: str, speed: float = 1.0
) -> tuple[bytes, dict[str, Any]]:
    """WAV of `text` in this voice; from the cache when the same text was spoken before."""
    vs.require_consent(voice)  # no audio for a voice without consent
    if voice.status == "archived":
        raise AppError("VOICE_NOT_READY", 409, voice_id=voice.id, voice_status=voice.status)
    text = " ".join(text.split())[:MAX_SPEAK_CHARS]
    if not text:
        raise AppError("TTS_EMPTY")
    cache = vs.file_in(data_dir, voice, f"cache/{model.id}")
    cache.mkdir(parents=True, exist_ok=True)
    hit = cache / f"{cache_key(model, language, text, speed)}.wav"
    if hit.is_file():
        return hit.read_bytes(), {"cached": True, "chunks": 0, "seconds": 0.0}
    ref, ref_text = reference_of(data_dir, voice, model)
    worker = engines.get(model.engine)
    samples: list[float] = []
    rate = 0
    seconds = 0.0
    parts = _chunks(text)
    for i, chunk in enumerate(parts):
        out = cache / f"part-{new_id()}.wav"
        try:
            answer = worker.speak(chunk, ref, ref_text, language, out, speed)
            wav = read_wav(out)
        finally:
            out.unlink(missing_ok=True)
        if i and wav.rate == rate:
            samples.extend([0.0] * int(rate * PAUSE_S))
        rate = wav.rate
        samples.extend(wav.samples)
        seconds += float(answer.get("seconds") or 0)
    tmp = hit.with_suffix(".part")
    write_wav16(tmp, samples, rate)
    tmp.replace(hit)
    return hit.read_bytes(), {"cached": False, "chunks": len(parts), "seconds": round(seconds, 2)}


# --- V6: listening evaluation --------------------------------------------------------------


def _session_row(session: Session, voice: Voice, eval_id: str) -> VoiceEval:
    row = session.get(VoiceEval, eval_id)
    if row is None or row.voice_id != voice.id or row.rater:
        raise AppError("VOICE_EVAL_NOT_FOUND", 404, eval_id=eval_id)
    return row


def held_out(session: Session, data_dir: Path, voice: Voice, model: VoiceModel, script: str) -> list[str]:
    """Sentences of an approved list that were never used as this voice's reference clips."""
    detail = vs.script_detail(session, data_dir, voice, script)
    if not detail.get("approved"):
        raise AppError("VOICE_SCRIPT_INVALID", reason="not_approved")
    used = set()
    for m in models_of(session, voice.id):
        ref = vs.file_in(data_dir, voice, m.artifact_path).parent / "reference.txt"
        if ref.is_file():
            used.add(ref.read_text(encoding="utf-8").strip())
    return [r["text"] for r in detail["sentences"] if r["text"] not in used]


def create_eval(
    session: Session,
    data_dir: Path,
    engines: Engines,
    current_voice: Any,
    voice: Voice,
    model: VoiceModel,
    script: str,
    count: int,
    seed: int,
) -> VoiceEval:
    """Speak the held-out sentences with the voice model and with the current Lao voice, shuffle
    them under neutral codes with `seed`, and keep the key hidden in the session row."""
    vs.require_consent(voice)
    sentences = held_out(session, data_dir, voice, model, script)
    rng = random.Random(seed)
    rng.shuffle(sentences)
    sentences = sentences[: max(1, min(count, EVAL_MAX_ITEMS))]
    if not sentences:
        raise AppError("VOICE_EVAL_NO_SENTENCES", 409)
    language = json.loads(model.measured_json or "{}").get("language", "lo")
    row = VoiceEval(voice_id=voice.id, model_id=model.id, session_id=None, rater="")
    folder = vs.file_in(data_dir, voice, f"eval/{row.id}")
    folder.mkdir(parents=True, exist_ok=False)
    entries: list[dict[str, Any]] = []
    for text in sentences:
        audio, _ = speak(data_dir, engines, voice, model, text, language)
        entries.append({"label": "voice", "text": text, "audio": audio})
        if language == "lo":  # the current Lao voice (MMS-TTS) to compare with
            entries.append({"label": "current", "text": text, "audio": current_voice.speak(text)})
    rng.shuffle(entries)
    items = []
    for n, e in enumerate(entries, 1):
        code = f"A{n:03d}"
        (folder / f"{code}.wav").write_bytes(e["audio"])
        items.append({"item": code, "label": e["label"], "text": e["text"]})
    row.session_id = row.id
    row.scores_json = json.dumps(
        {"status": "open", "seed": seed, "script": script, "language": language, "items": items}, ensure_ascii=False
    )
    session.add(row)
    session.commit()
    return row


def ratings_of(session: Session, row: VoiceEval) -> list[VoiceEval]:
    q = select(VoiceEval).where(VoiceEval.session_id == row.id, VoiceEval.rater != "")
    return list(session.exec(q))


def eval_public(session: Session, row: VoiceEval) -> dict[str, Any]:
    """What a rater may see: codes and texts. Labels only after the session is finished."""
    data = json.loads(row.scores_json or "{}")
    done = data.get("status") in ("finished", "approved", "rejected")
    items = [
        {"item": i["item"], "text": i["text"], **({"label": i["label"]} if done else {})} for i in data.get("items", [])
    ]
    raters = [r.rater for r in ratings_of(session, row)]
    return {
        "id": row.id,
        "model_id": row.model_id,
        "status": data.get("status"),
        "seed": data.get("seed"),
        "script": data.get("script"),
        "items": items,
        "raters": raters,
        "summary": data.get("summary") if done else None,
        "created_at": row.created_at.isoformat(),
    }


def add_ratings(session: Session, voice: Voice, row: VoiceEval, rater: str, ratings: list[dict[str, Any]]) -> None:
    data = json.loads(row.scores_json or "{}")
    if data.get("status") != "open":
        raise AppError("VOICE_EVAL_CLOSED", 409)
    codes = {i["item"] for i in data.get("items", [])}
    clean = []
    for r in ratings:
        if r.get("item") not in codes:
            raise AppError("VOICE_EVAL_INVALID", item=str(r.get("item")))
        scores = {}
        for d in DIMENSIONS:
            v = r.get(d)
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 5):
                raise AppError("VOICE_EVAL_INVALID", item=r["item"], field=d)
            scores[d] = v
        clean.append(
            {
                "item": r["item"],
                **scores,
                "dropped_or_added": str(r.get("dropped_or_added") or "")[:500],
                "tone_errors": str(r.get("tone_errors") or "")[:500],
                "notes": str(r.get("notes") or "")[:1000],
            }
        )
    for old in ratings_of(session, row):
        if old.rater == rater:  # a rater may correct their sheet while the session is open
            session.delete(old)
    session.add(
        VoiceEval(
            voice_id=voice.id,
            model_id=row.model_id,
            session_id=row.id,
            rater=rater,
            scores_json=json.dumps(clean, ensure_ascii=False),
        )
    )
    session.commit()


def finish(session: Session, row: VoiceEval) -> dict[str, Any]:
    """Close the session and reveal the labels with the per-label summary."""
    from voice_lab.blind import score

    data = json.loads(row.scores_json or "{}")
    if data.get("status") != "open":
        raise AppError("VOICE_EVAL_CLOSED", 409)
    sheets = ratings_of(session, row)
    if not sheets:
        raise AppError("VOICE_EVAL_NO_RATINGS", 409)
    key = {"runs": [{"label": "voice"}, {"label": "current"}], "items": data["items"]}
    rows = [
        {
            "item": r["item"],
            "rater": s.rater,
            **{d: r.get(d) for d in DIMENSIONS},
            "dropped_or_added": bool(r.get("dropped_or_added")),
            "tone_errors": bool(r.get("tone_errors")),
        }
        for s in sheets
        for r in json.loads(s.scores_json or "[]")
    ]
    data["summary"] = score(key, rows)
    data["status"] = "finished"
    data["finished_at"] = now().isoformat()
    row.scores_json = json.dumps(data, ensure_ascii=False)
    session.add(row)
    session.commit()
    return data["summary"]


def decide(session: Session, data_dir: Path, voice: Voice, row: VoiceEval, approve: bool) -> None:
    """The user's decision on a finished session. Approving makes the voice ready."""
    data = json.loads(row.scores_json or "{}")
    if data.get("status") != "finished":
        raise AppError("VOICE_EVAL_NOT_FINISHED", 409)
    data["status"] = "approved" if approve else "rejected"
    row.scores_json = json.dumps(data, ensure_ascii=False)
    session.add(row)
    if approve:
        voice.status = "ready"
        voice.updated_at = now()
        session.add(voice)
    session.commit()
    vs.write_files(session, data_dir, voice)


def evals_of(session: Session, voice_id: str) -> list[VoiceEval]:
    q = (
        select(VoiceEval)
        .where(VoiceEval.voice_id == voice_id, VoiceEval.rater == "")
        .order_by(col(VoiceEval.created_at).desc())
    )
    return list(session.exec(q))


def approved_model_ids(session: Session, voice: Voice) -> set[str]:
    return {
        r.model_id
        for r in evals_of(session, voice.id)
        if r.model_id and json.loads(r.scores_json or "{}").get("status") == "approved"
    }
