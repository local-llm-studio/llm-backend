"""Voice Studio: voices, consent, and (V3) recording sessions and takes."""

import json
import os
import re
from typing import Any, Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlmodel import Session
from starlette.concurrency import run_in_threadpool

from .. import __version__
from ..errors import AppError
from ..models import Voice, VoiceModel, VoiceSession, VoiceTake, now
from ..services import voice_speak
from ..services import voices as service
from ..voice.wavinfo import Limits
from . import settings as settings_router
from .deps import SessionDep

router = APIRouter()

Lang = Literal["lo", "th", "en"]


class ConsentBody(BaseModel):
    kind: Literal["own", "other"]
    speaker_name: str = Field(min_length=1, max_length=120)
    confirmed: bool = False  # own voice
    date: str | None = Field(default=None, max_length=10)  # another person: YYYY-MM-DD
    note: str = Field(default="", max_length=2000)


class CreateBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    languages: list[Lang] = Field(min_length=1, max_length=3)
    consent: ConsentBody


class UpdateBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    icon: str | None = Field(default=None, max_length=16)  # one emoji; "" = the name's first letter
    languages: list[Lang] | None = Field(default=None, min_length=1, max_length=3)
    # "ready" needs an approved listening test (V6); "recording" is set by the first take
    status: Literal["draft", "archived"] | None = None


def _get(session: Session, voice_id: str) -> Voice:
    voice = session.get(Voice, voice_id)
    if voice is None:
        raise AppError("VOICE_NOT_FOUND", 404, voice_id=voice_id)
    return voice


def _dir(request: Request):
    return request.app.state.cfg.data_dir


@router.get("/api/voices")
def list_voices(request: Request, session: SessionDep) -> dict:
    data_dir = _dir(request)
    return {
        "root": str(service.root(data_dir)),
        "items": [service.to_dict(session, data_dir, v) for v in service.all_voices(session)],
    }


@router.post("/api/voices")
def create_voice(body: CreateBody, request: Request, session: SessionDep) -> dict:
    languages = list(dict.fromkeys(body.languages))
    voice = service.create(session, _dir(request), body.name.strip(), languages, body.consent.model_dump())
    return service.to_dict(session, _dir(request), voice)


@router.patch("/api/voices/{voice_id}")
def update_voice(voice_id: str, body: UpdateBody, request: Request, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    if body.name is not None:
        voice.name = body.name.strip()
    if body.icon is not None:
        voice.icon = "".join(body.icon.split())
    if body.languages is not None:
        voice.languages_json = json.dumps(list(dict.fromkeys(body.languages)))
    if body.status == "archived":
        voice.status = "archived"
    elif body.status == "draft" and voice.status == "archived":
        voice.status = "draft"
    voice.updated_at = now()
    session.add(voice)
    session.commit()
    service.write_files(session, _dir(request), voice)
    return service.to_dict(session, _dir(request), voice)


@router.post("/api/voices/{voice_id}/consent-file")
async def add_consent_file(voice_id: str, request: Request, session: SessionDep, name: str) -> dict:
    """A consent note or scan (PDF, PNG, JPG or TXT, up to 10 MB), stored in consent/."""
    voice = _get(session, voice_id)
    data = await request.body()
    service.add_consent_file(session, _dir(request), voice, name, data)
    return service.to_dict(session, _dir(request), voice)


@router.delete("/api/voices/{voice_id}/consent-file/{name}")
def remove_consent_file(voice_id: str, name: str, request: Request, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    service.remove_consent_file(session, _dir(request), voice, name)
    return service.to_dict(session, _dir(request), voice)


@router.get("/api/voices/{voice_id}/delete-preview")
def delete_preview(voice_id: str, request: Request, session: SessionDep) -> dict:
    return service.folder_contents(_dir(request), _get(session, voice_id))


@router.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str, request: Request, session: SessionDep) -> dict:
    service.delete(session, _dir(request), _get(session, voice_id))
    return {"deleted": voice_id}


# --- V3: recording sessions and takes -------------------------------------------------------


class SessionBody(BaseModel):
    device_label: str = Field(default="", max_length=300)
    sample_rate: int = Field(ge=8000, le=384000)
    channels: int = Field(ge=1, le=8)
    requested: dict[str, Any] = Field(default_factory=dict)
    applied: dict[str, Any] = Field(default_factory=dict)
    room_note: str = Field(default="", max_length=300)
    distance_note: str = Field(default="", max_length=300)
    notes: str = Field(default="", max_length=2000)


class TakeUpdate(BaseModel):
    review_status: Literal["unreviewed", "accepted", "rejected"] | None = None
    text: str | None = Field(default=None, min_length=1, max_length=service.MAX_TEXT)
    trim_start_ms: int | None = Field(default=None, ge=0)
    trim_end_ms: int | None = Field(default=None, ge=0)


def _take(session: Session, voice: Voice, take_id: str) -> VoiceTake:
    take = session.get(VoiceTake, take_id)
    if take is None or take.voice_id != voice.id:
        raise AppError("VOICE_TAKE_NOT_FOUND", 404, take_id=take_id)
    return take


def _small(value: dict[str, Any]) -> str:
    """Constraint readouts from the browser: plain values only, size-limited."""
    clean = {str(k)[:60]: v for k, v in value.items() if isinstance(v, (bool, int, float, str)) and len(str(v)) <= 200}
    return json.dumps(dict(list(clean.items())[:30]))


@router.get("/api/voices/{voice_id}/sessions")
def list_sessions(voice_id: str, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    takes = service.takes_of(session, voice.id)
    return {"items": [service.session_dict(s, takes) for s in service.sessions_of(session, voice.id)]}


@router.post("/api/voices/{voice_id}/sessions")
def start_session(voice_id: str, body: SessionBody, session: SessionDep) -> dict:
    """A new recording sitting. Returns what differs from the earlier sessions (another
    microphone, sample rate or audio processing makes the voice less consistent)."""
    voice = _get(session, voice_id)
    service.require_consent(voice)
    earlier = service.sessions_of(session, voice.id)
    rec = VoiceSession(
        voice_id=voice.id,
        device_label=body.device_label,
        sample_rate=body.sample_rate,
        channels=body.channels,
        requested_constraints_json=_small(body.requested),
        applied_constraints_json=_small(body.applied),
        room_note=body.room_note,
        distance_note=body.distance_note,
        notes=body.notes,
        app_version=__version__,
    )
    differences = service.session_differences(earlier, rec)
    session.add(rec)
    session.commit()
    return {**service.session_dict(rec, []), "differences": differences}


@router.get("/api/voices/{voice_id}/takes")
def list_takes(voice_id: str, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    return {"items": [service.take_dict(t) for t in service.takes_of(session, voice.id)]}


@router.post("/api/voices/{voice_id}/takes")
async def add_take(
    voice_id: str,
    request: Request,
    session: SessionDep,
    session_id: str,
    language: str,
    text: str = Query(max_length=service.MAX_TEXT),
) -> dict:
    """One recorded sentence as WAV (PCM, mono) in the request body."""
    voice = _get(session, voice_id)
    rec = session.get(VoiceSession, session_id)
    if rec is None:
        raise AppError("VOICE_SESSION_INVALID", 404)
    audio = await request.body()
    values = settings_router.read_all(session)
    limits = Limits(min_s=float(values["voices.take_min_s"]), max_s=float(values["voices.take_max_s"]))
    take = service.save_take(session, _dir(request), voice, rec, language, text, audio, limits)
    return service.take_dict(take)


@router.post("/api/voices/{voice_id}/takes/import")
async def import_take(
    voice_id: str,
    request: Request,
    session: SessionDep,
    language: str,
    text: str = Query(max_length=service.MAX_TEXT),
) -> dict:
    """A recording made outside the app (a phone's voice recorder: m4a, mp3, wav, ...) as the raw
    request body: converted to WAV on this PC, then checked and stored like a recorded take."""
    voice = _get(session, voice_id)
    audio = await request.body()
    values = settings_router.read_all(session)
    limits = Limits(min_s=float(values["voices.take_min_s"]), max_s=float(values["voices.take_max_s"]))
    take = await run_in_threadpool(service.import_take, session, _dir(request), voice, language, text, audio, limits)
    return service.take_dict(take)


@router.get("/api/voices/{voice_id}/takes/{take_id}/audio")
def take_audio(voice_id: str, take_id: str, request: Request, session: SessionDep) -> FileResponse:
    voice = _get(session, voice_id)
    take = _take(session, voice, take_id)
    path = service.file_in(_dir(request), voice, take.audio_path)
    if not path.is_file():
        raise AppError("VOICE_TAKE_NOT_FOUND", 404, take_id=take_id)
    return FileResponse(path, media_type="audio/wav")


@router.patch("/api/voices/{voice_id}/takes/{take_id}")
def update_take(voice_id: str, take_id: str, body: TakeUpdate, request: Request, session: SessionDep) -> dict:
    """Review status, the transcript (what was actually said) and a non-destructive trim
    (points stored with the take; the original file is not changed)."""
    voice = _get(session, voice_id)
    take = _take(session, voice, take_id)
    if body.review_status is not None:
        take.review_status = body.review_status
    if body.text is not None:
        take.text = body.text.strip()
    if body.trim_start_ms is not None or body.trim_end_ms is not None:
        start = body.trim_start_ms or 0
        end = take.duration_ms if body.trim_end_ms is None else body.trim_end_ms
        if not 0 <= start < end <= take.duration_ms:
            raise AppError("VOICE_TRIM_INVALID", start=start, end=end, duration=take.duration_ms)
        quality = json.loads(take.quality_json or "{}")
        quality["trim"] = {"start_ms": start, "end_ms": end}
        take.quality_json = json.dumps(quality)
    session.add(take)
    session.commit()
    service.write_files(session, _dir(request), voice)
    return service.take_dict(take)


@router.delete("/api/voices/{voice_id}/takes/{take_id}")
def delete_take(voice_id: str, take_id: str, request: Request, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    service.delete_take(session, _dir(request), voice, _take(session, voice, take_id))
    return {"deleted": take_id}


# --- V3: script bank -----------------------------------------------------------------------


class ScriptApprove(BaseModel):
    reviewer: str = Field(min_length=1, max_length=120)


def _cps(session: Session) -> float:
    return float(settings_router.read_all(session)["voices.read_chars_per_s"])


@router.get("/api/voices/{voice_id}/scripts")
def list_scripts(voice_id: str, request: Request, session: SessionDep) -> dict:
    return {"items": service.scripts(_dir(request), _get(session, voice_id), _cps(session))}


@router.post("/api/voices/{voice_id}/scripts")
async def add_script(
    voice_id: str,
    request: Request,
    session: SessionDep,
    language: str,
    name: str | None = None,
    title: str = Query("", max_length=120),
    written_by_me: bool = False,
    reviewer: str = Query("", max_length=120),
) -> dict:
    """A sentence list (UTF-8 text, one sentence per line) in the body, kept in scripts/. The
    title can be in any language; the file name is generated unless a safe `name` is given."""
    voice = _get(session, voice_id)
    raw = await request.body()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise AppError("VOICE_SCRIPT_INVALID", reason="encoding") from e
    service.add_script(_dir(request), voice, name, language, text, written_by_me, reviewer, title)
    return {"items": service.scripts(_dir(request), voice, _cps(session))}


@router.get("/api/voices/{voice_id}/scripts/{name}")
def get_script(voice_id: str, name: str, request: Request, session: SessionDep) -> dict:
    return service.script_detail(session, _dir(request), _get(session, voice_id), name)


@router.post("/api/voices/{voice_id}/scripts/{name}/approve")
def approve_script(voice_id: str, name: str, body: ScriptApprove, request: Request, session: SessionDep) -> dict:
    """A Lao reader checked the list (Lao scripts need a Lao reader)."""
    voice = _get(session, voice_id)
    service.approve_script(_dir(request), voice, name, body.reviewer)
    return {"items": service.scripts(_dir(request), voice, _cps(session))}


@router.delete("/api/voices/{voice_id}/scripts/{name}")
def delete_script(voice_id: str, name: str, request: Request, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    service.delete_script(_dir(request), voice, name)
    return {"items": service.scripts(_dir(request), voice, _cps(session))}


@router.post("/api/voices/{voice_id}/takes/{take_id}/asr-hint")
async def asr_hint(voice_id: str, take_id: str, request: Request, session: SessionDep) -> dict:
    """What Whisper hears in the take, shown next to the transcript as a hint only. It never
    changes the take's text or review status. The model and language setting used are kept."""
    voice = _get(session, voice_id)
    take = _take(session, voice, take_id)
    values = settings_router.read_all(session)
    if not values.get(f"voices.asr_hint.{take.language}", False):
        raise AppError("VOICE_HINT_OFF", 409, language=take.language)
    path = service.file_in(_dir(request), voice, take.audio_path)
    result = await run_in_threadpool(request.app.state.whisper.transcribe, str(path), take.language)
    session.refresh(take)
    quality = json.loads(take.quality_json or "{}")
    quality["asr_hint"] = {
        "text": result.get("text", ""),
        "model": values["voice.whisper_model"],
        "language_setting": take.language,
        "detected_language": result.get("language"),
        "device": result.get("device"),
        "at": now().isoformat(),
    }
    take.quality_json = json.dumps(quality, ensure_ascii=False)
    session.add(take)
    session.commit()
    return service.take_dict(take)


# --- V5-V6: voice models and listening evaluation --------------------------------------------


class ModelBody(BaseModel):
    engine: Literal["omnivoice", "sebridge"]
    take_id: str = Field(max_length=64)


class TryBody(BaseModel):
    text: str = Field(min_length=1, max_length=voice_speak.MAX_SPEAK_CHARS)


class EvalBody(BaseModel):
    model_id: str = Field(max_length=64)
    script: str = Field(max_length=60)
    count: int = Field(default=8, ge=1, le=voice_speak.EVAL_MAX_ITEMS)
    seed: int | None = Field(default=None, ge=0, le=2**31)


class RatingItem(BaseModel):
    item: str = Field(max_length=10)
    intelligibility: int | None = Field(default=None, ge=1, le=5)
    naturalness: int | None = Field(default=None, ge=1, le=5)
    similarity: int | None = Field(default=None, ge=1, le=5)
    pronunciation: int | None = Field(default=None, ge=1, le=5)
    dropped_or_added: str = Field(default="", max_length=500)
    tone_errors: str = Field(default="", max_length=500)
    notes: str = Field(default="", max_length=1000)


class RatingsBody(BaseModel):
    rater: str = Field(min_length=1, max_length=120)
    ratings: list[RatingItem] = Field(min_length=1, max_length=2 * voice_speak.EVAL_MAX_ITEMS)


class DecideBody(BaseModel):
    approve: bool


def _model(session: Session, voice: Voice, model_id: str) -> VoiceModel:
    m = session.get(VoiceModel, model_id)
    if m is None or m.voice_id != voice.id:
        raise AppError("VOICE_MODEL_NOT_FOUND", 404, model_id=model_id)
    return m


@router.get("/api/voices/speakers")
def speakers(session: SessionDep) -> dict:
    """Voices the app may read with (V7): ready, consent recorded, an approved voice model."""
    out = []
    for voice in service.all_voices(session):
        if voice.status != "ready" or not service.consent_ok(voice):
            continue
        approved = voice_speak.approved_model_ids(session, voice)
        for m in voice_speak.models_of(session, voice.id):
            if m.id in approved:
                language = json.loads(m.measured_json or "{}").get("language", "lo")
                out.append(
                    {
                        "model_id": m.id,
                        "voice_id": voice.id,
                        "voice_name": voice.name,
                        "engine": m.engine,
                        "language": language,
                    }
                )
    return {"items": out}


@router.get("/api/voices/engines")
def engines_status(request: Request) -> dict:
    """Which cloning engines are installed in DATA_DIR/voice-lab (and loaded now)."""
    return request.app.state.voice_engines.status()


@router.get("/api/voices/{voice_id}/models")
def list_models(voice_id: str, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    approved = voice_speak.approved_model_ids(session, voice)
    return {
        "items": [
            {**voice_speak.model_dict(m), "approved": m.id in approved}
            for m in voice_speak.models_of(session, voice.id)
        ]
    }


@router.post("/api/voices/{voice_id}/models")
def create_model(voice_id: str, body: ModelBody, request: Request, session: SessionDep) -> dict:
    """V5, zero-shot: an accepted take becomes the reference voice for an engine."""
    voice = _get(session, voice_id)
    take = _take(session, voice, body.take_id)
    return voice_speak.model_dict(voice_speak.create_reference(session, _dir(request), voice, body.engine, take))


@router.delete("/api/voices/{voice_id}/models/{model_id}")
def delete_model(voice_id: str, model_id: str, request: Request, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    voice_speak.delete_model(session, _dir(request), voice, _model(session, voice, model_id))
    return {"deleted": model_id}


@router.get("/api/voices/{voice_id}/models/{model_id}/reference")
def model_reference(voice_id: str, model_id: str, request: Request, session: SessionDep) -> FileResponse:
    voice = _get(session, voice_id)
    ref, _ = voice_speak.reference_of(_dir(request), voice, _model(session, voice, model_id))
    return FileResponse(ref, media_type="audio/wav")


@router.post("/api/voices/{voice_id}/models/{model_id}/try")
async def try_model(voice_id: str, model_id: str, body: TryBody, request: Request, session: SessionDep) -> Response:
    """Hear a sentence in this voice (also before it is approved; the app's reading uses only
    approved voices)."""
    voice = _get(session, voice_id)
    model = _model(session, voice, model_id)
    language = json.loads(model.measured_json or "{}").get("language", "lo")
    wav, meta = await run_in_threadpool(
        voice_speak.speak, _dir(request), request.app.state.voice_engines, voice, model, body.text, language
    )
    return Response(
        wav,
        media_type="audio/wav",
        headers={"X-Voice-Seconds": str(meta["seconds"]), "X-Voice-Cached": str(meta["cached"]).lower()},
    )


@router.get("/api/voices/{voice_id}/evals")
def list_evals(voice_id: str, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    return {"items": [voice_speak.eval_public(session, r) for r in voice_speak.evals_of(session, voice.id)]}


@router.post("/api/voices/{voice_id}/evals")
async def create_eval(voice_id: str, body: EvalBody, request: Request, session: SessionDep) -> dict:
    """V6: a blind session on held-out sentences (never used as a reference), the voice model
    against the current Lao voice; order shuffled with a stored seed."""
    voice = _get(session, voice_id)
    model = _model(session, voice, body.model_id)
    seed = body.seed if body.seed is not None else int.from_bytes(os.urandom(3), "big")
    row = await run_in_threadpool(
        voice_speak.create_eval,
        session,
        _dir(request),
        request.app.state.voice_engines,
        request.app.state.tts,
        voice,
        model,
        body.script,
        body.count,
        seed,
    )
    return voice_speak.eval_public(session, row)


@router.get("/api/voices/{voice_id}/evals/{eval_id}/items/{item}/audio")
def eval_audio(voice_id: str, eval_id: str, item: str, request: Request, session: SessionDep) -> FileResponse:
    voice = _get(session, voice_id)
    row = voice_speak._session_row(session, voice, eval_id)
    if not re.fullmatch(r"A\d{3}", item):
        raise AppError("VOICE_EVAL_INVALID", item=item)
    path = service.file_in(_dir(request), voice, f"eval/{row.id}/{item}.wav")
    if not path.is_file():
        raise AppError("VOICE_EVAL_NOT_FOUND", 404, eval_id=eval_id)
    return FileResponse(path, media_type="audio/wav")


@router.post("/api/voices/{voice_id}/evals/{eval_id}/ratings")
def add_ratings(voice_id: str, eval_id: str, body: RatingsBody, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    row = voice_speak._session_row(session, voice, eval_id)
    voice_speak.add_ratings(session, voice, row, body.rater.strip(), [r.model_dump() for r in body.ratings])
    return voice_speak.eval_public(session, row)


@router.post("/api/voices/{voice_id}/evals/{eval_id}/finish")
def finish_eval(voice_id: str, eval_id: str, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    row = voice_speak._session_row(session, voice, eval_id)
    voice_speak.finish(session, row)
    return voice_speak.eval_public(session, row)


@router.post("/api/voices/{voice_id}/evals/{eval_id}/decide")
def decide_eval(voice_id: str, eval_id: str, body: DecideBody, request: Request, session: SessionDep) -> dict:
    """Approving a finished session makes the voice ready, so the app may read with it."""
    voice = _get(session, voice_id)
    row = voice_speak._session_row(session, voice, eval_id)
    voice_speak.decide(session, _dir(request), voice, row, body.approve)
    return voice_speak.eval_public(session, row)
