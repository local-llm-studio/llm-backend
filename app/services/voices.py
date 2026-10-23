"""Voice Studio (VoiceStudio_1.md): voice folders under DATA_DIR/voices/<id>/ and consent.

A voice belongs to a named person. The user's own voice needs a confirmation; another person's
voice needs that person's consent recorded here (name, date, a note and/or an attached file).
Nothing inside a voice folder is ever executed, and every path is checked to stay inside it.
"""

import json
import re
import secrets
import shutil
from pathlib import Path
from typing import Any

from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import Voice, VoiceSession, VoiceTake, now

FORMAT = "local-llm-studio.voice/1"
SUBDIRS = ("consent", "recordings", "scripts", "datasets", "models", "eval")
LANGUAGES = ("lo", "th", "en")
STATUSES = ("draft", "recording", "ready", "archived")
VOICE_ID = re.compile(r"^[a-z0-9]{12}$")
CONSENT_FILE = re.compile(r"^[A-Za-z0-9_.-]{1,80}\.(pdf|png|jpg|jpeg|txt)$", re.IGNORECASE)
MAX_CONSENT_BYTES = 10 * 1024 * 1024


def root(data_dir: Path) -> Path:
    return data_dir / "voices"


def _inside(base: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
    except ValueError:
        return False
    return path.resolve() != base.resolve()


def folder_of(data_dir: Path, voice: Voice) -> Path:
    """The voice's folder, only if it is where it must be: DATA_DIR/voices/<id>."""
    folder = Path(voice.folder_path)
    if not VOICE_ID.fullmatch(voice.id) or folder.name != voice.id or not _inside(root(data_dir), folder):
        raise AppError("VOICE_FOLDER_INVALID", path=voice.folder_path)
    return folder


def file_in(data_dir: Path, voice: Voice, relative: str) -> Path:
    folder = folder_of(data_dir, voice)
    path = folder / relative
    if not _inside(folder, path):
        raise AppError("VOICE_FOLDER_INVALID", path=relative)
    return path


def new_voice_id(session: Session) -> str:
    while True:
        vid = secrets.token_hex(6)  # 12 safe characters, never derived from a name
        if session.get(Voice, vid) is None:
            return vid


def make_consent(body: dict[str, Any]) -> dict[str, Any]:
    """Own voice: a confirmation. Another person: their name and a date, plus a note or a file
    (the file can be attached right after creating)."""
    kind = body.get("kind")
    speaker = str(body.get("speaker_name") or "").strip()
    if not speaker:
        raise AppError("VOICE_CONSENT_MISSING", field="speaker_name")
    if kind == "own":
        if body.get("confirmed") is not True:
            raise AppError("VOICE_CONSENT_MISSING", field="confirmed")
        return {"kind": "own", "speaker_name": speaker, "confirmed_at": now().isoformat()}
    if kind == "other":
        date = str(body.get("date") or "")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            raise AppError("VOICE_CONSENT_MISSING", field="date")
        note = str(body.get("note") or "").strip()
        return {
            "kind": "other",
            "speaker_name": speaker,
            "date": date,
            "note": note,
            "files": [],
            "recorded_at": now().isoformat(),
        }
    raise AppError("VOICE_CONSENT_MISSING", field="kind")


def consent_ok(voice: Voice) -> bool:
    c = json.loads(voice.consent_json or "{}")
    if c.get("kind") == "own":
        return bool(c.get("confirmed_at"))
    if c.get("kind") == "other":
        return bool(c.get("date")) and bool(c.get("note") or c.get("files"))
    return False


def require_consent(voice: Voice) -> None:
    if not consent_ok(voice):
        raise AppError("VOICE_CONSENT_MISSING", 409, voice_id=voice.id)


def create(session: Session, data_dir: Path, name: str, languages: list[str], consent: dict[str, Any]) -> Voice:
    record = make_consent(consent)
    vid = new_voice_id(session)
    folder = root(data_dir) / vid
    try:
        for sub in SUBDIRS:
            (folder / sub).mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise AppError("VOICE_FOLDER_INVALID", path=str(folder)) from e
    voice = Voice(
        id=vid,
        folder_path=str(folder),
        name=name,
        speaker_name=record["speaker_name"],
        languages_json=json.dumps(languages),
        consent_json=json.dumps(record, ensure_ascii=False),
    )
    session.add(voice)
    session.commit()
    write_files(session, data_dir, voice)
    return voice


def write_files(session: Session, data_dir: Path, voice: Voice) -> None:
    """voice.json and consent/consent.json: readable copies; the database is the source of truth."""
    consent = json.loads(voice.consent_json or "{}")
    takes = session.exec(select(VoiceTake).where(VoiceTake.voice_id == voice.id)).all()
    data = {
        "format": FORMAT,
        "id": voice.id,
        "name": voice.name,
        "speaker_name": voice.speaker_name,
        "languages": json.loads(voice.languages_json or "[]"),
        "status": voice.status,
        "consent": consent,
        "takes": {s: sum(1 for t in takes if t.review_status == s) for s in ("unreviewed", "accepted", "rejected")},
        "created_at": voice.created_at.isoformat(),
        "updated_at": voice.updated_at.isoformat(),
    }
    for rel, content in (("voice.json", data), ("consent/consent.json", consent)):
        path = file_in(data_dir, voice, rel)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)


def add_consent_file(session: Session, data_dir: Path, voice: Voice, filename: str, data: bytes) -> Voice:
    if not CONSENT_FILE.fullmatch(filename):
        raise AppError("VOICE_FILE_INVALID", file=filename)
    if not data or len(data) > MAX_CONSENT_BYTES:
        raise AppError("VOICE_FILE_INVALID", file=filename, limit=MAX_CONSENT_BYTES)
    path = file_in(data_dir, voice, f"consent/{filename}")
    if path.exists():
        raise AppError("VOICE_FILE_EXISTS", 409, file=filename)
    path.write_bytes(data)
    consent = json.loads(voice.consent_json or "{}")
    consent.setdefault("files", []).append(filename)
    voice.consent_json = json.dumps(consent, ensure_ascii=False)
    voice.updated_at = now()
    session.add(voice)
    session.commit()
    write_files(session, data_dir, voice)
    return voice


def remove_consent_file(session: Session, data_dir: Path, voice: Voice, filename: str) -> Voice:
    """Take a consent file off the record and delete it. Without a note or another file, the
    voice then has no consent (it cannot be recorded or used until one is added)."""
    consent = json.loads(voice.consent_json or "{}")
    files = consent.get("files") or []
    if not CONSENT_FILE.fullmatch(filename) or filename not in files:
        raise AppError("VOICE_FILE_INVALID", 404, file=filename)
    file_in(data_dir, voice, f"consent/{filename}").unlink(missing_ok=True)
    consent["files"] = [f for f in files if f != filename]
    voice.consent_json = json.dumps(consent, ensure_ascii=False)
    voice.updated_at = now()
    session.add(voice)
    session.commit()
    write_files(session, data_dir, voice)
    return voice


def folder_contents(data_dir: Path, voice: Voice) -> dict[str, Any]:
    """Every file in the folder with its size, for the delete confirmation."""
    folder = folder_of(data_dir, voice)
    files = []
    for f in sorted(folder.rglob("*")) if folder.is_dir() else []:
        if f.is_file():
            files.append({"path": f.relative_to(folder).as_posix(), "bytes": f.stat().st_size})
    return {"folder": str(folder), "files": files, "bytes": sum(f["bytes"] for f in files)}


def delete(session: Session, data_dir: Path, voice: Voice) -> None:
    """Rows and the whole folder (recordings, datasets, models). Session records go with the voice.
    The files are removed through the file system; secure erasure is not guaranteed."""
    folder = folder_of(data_dir, voice)
    if folder.is_dir():
        shutil.rmtree(folder)
    session.delete(voice)
    session.commit()


def to_dict(session: Session, data_dir: Path, voice: Voice) -> dict[str, Any]:
    takes = session.exec(select(VoiceTake).where(VoiceTake.voice_id == voice.id)).all()
    sessions = session.exec(select(VoiceSession.id).where(VoiceSession.voice_id == voice.id)).all()
    return {
        "id": voice.id,
        "name": voice.name,
        "speaker_name": voice.speaker_name,
        "languages": json.loads(voice.languages_json or "[]"),
        "consent": json.loads(voice.consent_json or "{}"),
        "consent_ok": consent_ok(voice),
        "status": voice.status,
        "folder": voice.folder_path,
        "takes": {s: sum(1 for t in takes if t.review_status == s) for s in ("unreviewed", "accepted", "rejected")},
        "accepted_ms": sum(t.duration_ms for t in takes if t.review_status == "accepted"),
        "sessions": len(sessions),
        "created_at": voice.created_at.isoformat(),
        "updated_at": voice.updated_at.isoformat(),
    }


def all_voices(session: Session) -> list[Voice]:
    return list(session.exec(select(Voice).order_by(col(Voice.created_at).desc())))


# --- V3: recording sessions and takes -------------------------------------------------------

LANG_OF_TAKE = re.compile(r"^(lo|th|en)$")
MAX_TAKE_BYTES = 20 * 1024 * 1024
MAX_TEXT = 2000
# what a session is compared on; a difference makes the voice less consistent
SESSION_KEYS = ("device_label", "sample_rate", "channels")
CONSTRAINTS = ("echoCancellation", "noiseSuppression", "autoGainControl")


def session_differences(earlier: list[VoiceSession], new: VoiceSession) -> list[dict[str, Any]]:
    """What differs from the earlier sessions of the voice: microphone, sample rate, channels and
    the audio processing actually applied."""
    out: list[dict[str, Any]] = []
    if not earlier:
        return out
    applied_new = json.loads(new.applied_constraints_json or "{}")
    for key in SESSION_KEYS:
        before = sorted({str(getattr(s, key)) for s in earlier})
        if before != [str(getattr(new, key))]:
            out.append({"field": key, "before": before, "now": str(getattr(new, key))})
    for key in CONSTRAINTS:
        before = sorted({str(json.loads(s.applied_constraints_json or "{}").get(key)) for s in earlier})
        if before != [str(applied_new.get(key))]:
            out.append({"field": key, "before": before, "now": str(applied_new.get(key))})
    return out


def sessions_of(session: Session, voice_id: str) -> list[VoiceSession]:
    q = select(VoiceSession).where(VoiceSession.voice_id == voice_id).order_by(col(VoiceSession.started_at))
    return list(session.exec(q))


def takes_of(session: Session, voice_id: str) -> list[VoiceTake]:
    q = select(VoiceTake).where(VoiceTake.voice_id == voice_id).order_by(col(VoiceTake.created_at))
    return list(session.exec(q))


def session_dict(s: VoiceSession, takes: list[VoiceTake]) -> dict[str, Any]:
    """A session with level statistics of its takes, to spot a session much quieter than others."""
    mine = [t for t in takes if t.session_id == s.id]
    speech = [json.loads(t.quality_json or "{}").get("speech_rms_dbfs") for t in mine]
    speech = [x for x in speech if isinstance(x, (int, float))]
    noise = [json.loads(t.quality_json or "{}").get("noise_floor_dbfs") for t in mine]
    noise = [x for x in noise if isinstance(x, (int, float))]
    return {
        "id": s.id,
        "started_at": s.started_at.isoformat(),
        "device_label": s.device_label,
        "sample_rate": s.sample_rate,
        "channels": s.channels,
        "requested": json.loads(s.requested_constraints_json or "{}"),
        "applied": json.loads(s.applied_constraints_json or "{}"),
        "room_note": s.room_note,
        "distance_note": s.distance_note,
        "notes": s.notes,
        "app_version": s.app_version,
        "takes": len(mine),
        "speech_dbfs_mean": round(sum(speech) / len(speech), 1) if speech else None,
        "noise_dbfs_mean": round(sum(noise) / len(noise), 1) if noise else None,
    }


def take_dict(t: VoiceTake) -> dict[str, Any]:
    return {
        "id": t.id,
        "session_id": t.session_id,
        "language": t.language,
        "text": t.text,
        "audio_path": t.audio_path,
        "duration_ms": t.duration_ms,
        "sample_rate": t.sample_rate,
        "quality": json.loads(t.quality_json or "{}"),
        "review_status": t.review_status,
        "created_at": t.created_at.isoformat(),
    }


def save_take(
    session: Session,
    data_dir: Path,
    voice: Voice,
    rec_session: VoiceSession,
    language: str,
    text: str,
    audio: bytes,
    limits: Any,
) -> VoiceTake:
    """Check and store one recorded sentence. The WAV must be uncompressed PCM, mono; it is
    written once to recordings/<take id>.wav and never overwritten."""
    from ..voice.wavinfo import WavError, analyse, read_wav

    require_consent(voice)
    if rec_session.voice_id != voice.id:
        raise AppError("VOICE_SESSION_INVALID", 404)
    if not LANG_OF_TAKE.fullmatch(language):
        raise AppError("VOICE_TAKE_REJECTED", reason="language")
    text = text.strip()
    if not text or len(text) > MAX_TEXT:
        raise AppError("VOICE_TAKE_REJECTED", reason="text")
    if not audio or len(audio) > MAX_TAKE_BYTES:
        raise AppError("VOICE_TAKE_REJECTED", 413, reason="size", limit=MAX_TAKE_BYTES)
    take = VoiceTake(
        voice_id=voice.id,
        session_id=rec_session.id,
        language=language,
        text=text,
        audio_path="",
        duration_ms=0,
        sample_rate=0,
    )
    rel = f"recordings/{take.id}.wav"
    path = file_in(data_dir, voice, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(audio)
    try:
        wav = read_wav(tmp)
    except WavError as e:
        tmp.unlink(missing_ok=True)
        raise AppError("VOICE_TAKE_REJECTED", reason=e.code) from e
    if wav.fmt != "pcm" or wav.channels != 1:
        tmp.unlink(missing_ok=True)
        raise AppError("VOICE_TAKE_REJECTED", reason="not_pcm_mono")
    quality = analyse(wav, limits)
    tmp.unlink(missing_ok=True)
    try:
        with path.open("xb") as f:  # "x": fails if the file exists, so an original is never replaced
            f.write(audio)
    except FileExistsError as e:
        raise AppError("VOICE_FILE_EXISTS", 409, file=rel) from e
    take.audio_path = rel
    take.duration_ms = int(quality["duration_s"] * 1000)
    take.sample_rate = wav.rate
    take.quality_json = json.dumps(quality)
    session.add(take)
    if voice.status == "draft":
        voice.status = "recording"
    voice.updated_at = now()
    session.add(voice)
    session.commit()
    write_files(session, data_dir, voice)
    return take


# --- importing a recording made elsewhere (a phone's voice recorder) ---------------------------

IMPORT_LABEL = "Imported from files"  # the recording session the imported takes belong to
MAX_IMPORT_BYTES = 50 * 1024 * 1024
IMPORT_RATES = (16_000, 48_000)  # kept at its own rate, within this range


def to_wav(audio: bytes) -> tuple[bytes, int]:
    """Any audio file PyAV reads (m4a, mp3, aac, ogg, flac, wav) to 16-bit PCM mono WAV at its
    own rate (16-48 kHz). Done on this PC; the original is not kept."""
    import io
    import wave

    from ..voice import deps

    deps.require("av")  # comes with the voice extra (faster-whisper reads audio with it)
    import av

    try:
        with av.open(io.BytesIO(audio)) as box:
            stream = next(s for s in box.streams if s.type == "audio")
            rate = min(max(stream.rate or IMPORT_RATES[1], IMPORT_RATES[0]), IMPORT_RATES[1])
            resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
            pcm = bytearray()
            for frame in box.decode(stream):
                for out in resampler.resample(frame):
                    pcm += bytes(out.planes[0])[: out.samples * 2]
            for out in resampler.resample(None):  # what the resampler still holds
                pcm += bytes(out.planes[0])[: out.samples * 2]
    except (StopIteration, av.FFmpegError, ValueError) as e:
        raise AppError("VOICE_IMPORT_UNREADABLE", 400) from e
    if not pcm:
        raise AppError("VOICE_IMPORT_UNREADABLE", 400)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(pcm))
    return buf.getvalue(), rate


def import_session(session: Session, voice: Voice, rate: int) -> VoiceSession:
    """The one session of a voice that holds its imported takes (made on the first import)."""
    rec = session.exec(
        select(VoiceSession).where(VoiceSession.voice_id == voice.id, VoiceSession.device_label == IMPORT_LABEL)
    ).first()
    if rec is None:
        rec = VoiceSession(
            voice_id=voice.id,
            device_label=IMPORT_LABEL,
            sample_rate=rate,
            channels=1,
            notes="Recorded outside the app (e.g. a phone) and imported; its audio processing is unknown.",
        )
        session.add(rec)
        session.commit()
        session.refresh(rec)
    return rec


def import_take(
    session: Session, data_dir: Path, voice: Voice, language: str, text: str, audio: bytes, limits: Any
) -> VoiceTake:
    """A recording made elsewhere, as one take: converted to WAV, then checked like any take."""
    require_consent(voice)
    if not audio or len(audio) > MAX_IMPORT_BYTES:
        raise AppError("VOICE_TAKE_REJECTED", 413, reason="size", limit=MAX_IMPORT_BYTES)
    wav, rate = to_wav(audio)
    return save_take(session, data_dir, voice, import_session(session, voice, rate), language, text, wav, limits)


def delete_take(session: Session, data_dir: Path, voice: Voice, take: VoiceTake) -> None:
    """The take and its file. Its session record stays."""
    file_in(data_dir, voice, take.audio_path).unlink(missing_ok=True)
    session.delete(take)
    session.commit()
    write_files(session, data_dir, voice)


# --- V3: script bank -----------------------------------------------------------------------

SCRIPT_NAME = re.compile(r"^[A-Za-z0-9_-]{1,60}$")
MAX_SCRIPT_BYTES = 1024 * 1024
MAX_SENTENCES = 5000
# tone marks: Lao U+0EC8-0ECB, Thai U+0E48-0E4B
TONE_MARKS = {"lo": [chr(c) for c in range(0x0EC8, 0x0ECC)], "th": [chr(c) for c in range(0x0E48, 0x0E4C)]}


def script_lines(text: str) -> list[str]:
    """One sentence per line; blank lines and lines starting with # are skipped."""
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def script_stats(lines: list[str], language: str, chars_per_s: float) -> dict[str, Any]:
    """Counts only. Reading time is chars / a reading speed (a heuristic setting); coverage is
    distinct characters and tone marks, not phonetic coverage."""
    text = "".join(lines)
    letters = [ch for ch in text if not ch.isspace()]
    marks = TONE_MARKS.get(language, [])
    return {
        "sentences": len(lines),
        "characters": len(letters),
        "distinct_characters": len(set(letters)),
        "reading_seconds": round(len(letters) / chars_per_s) if chars_per_s > 0 else None,
        "chars_per_second": chars_per_s,
        "tone_marks": {f"U+{ord(m):04X}": text.count(m) for m in marks},
    }


def _script_paths(data_dir: Path, voice: Voice, name: str) -> tuple[Path, Path]:
    if not SCRIPT_NAME.fullmatch(name):
        raise AppError("VOICE_SCRIPT_INVALID", reason="name")
    return file_in(data_dir, voice, f"scripts/{name}.txt"), file_in(data_dir, voice, f"scripts/{name}.json")


def new_script_name(data_dir: Path, voice: Voice) -> str:
    """A safe file name for a list; the title the user gives (any language) is kept separately."""
    base = "list-" + now().strftime("%Y%m%d-%H%M%S")
    name, n = base, 1
    while (
        file_in(data_dir, voice, f"scripts/{name}.txt").exists()
        or file_in(data_dir, voice, f"scripts/{name}.json").exists()
    ):
        n += 1
        name = f"{base}-{n}"
    return name


def add_script(
    data_dir: Path,
    voice: Voice,
    name: str | None,
    language: str,
    text: str,
    written_by_me: bool,
    reviewer: str,
    title: str = "",
) -> dict[str, Any]:
    """Store a sentence list. A Lao list must come from the user or be approved by a Lao reader
    (VoiceStudio_1.md): written_by_me approves it; otherwise a reviewer approves it later."""
    name = name or new_script_name(data_dir, voice)
    if not LANG_OF_TAKE.fullmatch(language):
        raise AppError("VOICE_SCRIPT_INVALID", reason="language")
    if len(text.encode("utf-8")) > MAX_SCRIPT_BYTES:
        raise AppError("VOICE_SCRIPT_INVALID", reason="size")
    lines = script_lines(text)
    if not lines or len(lines) > MAX_SENTENCES:
        raise AppError("VOICE_SCRIPT_INVALID", reason="sentences", limit=MAX_SENTENCES)
    txt, meta = _script_paths(data_dir, voice, name)
    if txt.exists() or meta.exists():
        raise AppError("VOICE_FILE_EXISTS", 409, file=txt.name)
    txt.parent.mkdir(parents=True, exist_ok=True)
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # only Lao needs the approval; Thai and English lists are usable as they are
    approved = written_by_me or bool(reviewer.strip()) or language != "lo"
    record = {
        "name": name,
        "title": title.strip() or name,
        "language": language,
        "source": "mine" if written_by_me else "other",
        "approved": approved,
        "approved_by": "me" if written_by_me else reviewer.strip(),
        "approved_at": now().isoformat() if approved else None,
        "imported_at": now().isoformat(),
    }
    meta.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def approve_script(data_dir: Path, voice: Voice, name: str, reviewer: str) -> dict[str, Any]:
    _, meta = _script_paths(data_dir, voice, name)
    record = _read_meta(meta)
    if not reviewer.strip():
        raise AppError("VOICE_SCRIPT_INVALID", reason="reviewer")
    record.update(approved=True, approved_by=reviewer.strip(), approved_at=now().isoformat())
    meta.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def _read_meta(meta: Path) -> dict[str, Any]:
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AppError("VOICE_SCRIPT_NOT_FOUND", 404, file=meta.stem) from e


def scripts(data_dir: Path, voice: Voice, chars_per_s: float) -> list[dict[str, Any]]:
    folder = file_in(data_dir, voice, "scripts")
    out = []
    for meta in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        if not SCRIPT_NAME.fullmatch(meta.stem) or not meta.with_suffix(".txt").is_file():
            continue
        record = _read_meta(meta)
        lines = script_lines(meta.with_suffix(".txt").read_text(encoding="utf-8"))
        out.append({**record, "stats": script_stats(lines, record.get("language", ""), chars_per_s)})
    return out


def script_detail(session: Session, data_dir: Path, voice: Voice, name: str) -> dict[str, Any]:
    """The sentences with how often each was recorded and accepted (matched by exact text)."""
    txt, meta = _script_paths(data_dir, voice, name)
    record = _read_meta(meta)
    if not txt.is_file():
        raise AppError("VOICE_SCRIPT_NOT_FOUND", 404, file=name)
    takes = takes_of(session, voice.id)
    rows = []
    for i, line in enumerate(script_lines(txt.read_text(encoding="utf-8")), 1):
        mine = [t for t in takes if t.text == line]
        rows.append(
            {
                "index": i,
                "text": line,
                "takes": len(mine),
                "accepted": sum(1 for t in mine if t.review_status == "accepted"),
            }
        )
    return {**record, "sentences": rows}


def delete_script(data_dir: Path, voice: Voice, name: str) -> None:
    txt, meta = _script_paths(data_dir, voice, name)
    txt.unlink(missing_ok=True)
    meta.unlink(missing_ok=True)
