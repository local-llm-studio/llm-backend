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
