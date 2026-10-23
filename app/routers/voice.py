"""Voice: status, explicit model downloads, transcription and Lao text-to-speech."""

import logging
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..errors import AppError
from ..models import Voice, VoiceModel
from ..services import voice_speak
from ..services import voices as voices_service
from ..voice.models import HF_WHISPER
from . import settings as settings_router
from .deps import SessionDep

WAKE_LANGUAGES = ("lo", "th", "en")  # the languages a wake phrase can be in
router = APIRouter()
log = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 25 * 1024 * 1024


class TTSBody(BaseModel):
    text: str
    lang: Literal["lo", "th", "en"] = "lo"
    # a voice model (Voice Studio); default: the one chosen in Settings for this language
    voice: str | None = Field(default=None, max_length=64)


class DownloadBody(BaseModel):
    kind: str  # "whisper" | "tts"
    size: str | None = None


def _whisper_size(session) -> str:
    return settings_router.read_all(session)["voice.whisper_model"]


@router.get("/api/voice/status")
def voice_status(request: Request, session: SessionDep) -> dict:
    st = request.app.state
    size = _whisper_size(session)
    return {
        "whisper": st.whisper.status(),
        "tts": st.tts.status(),
        "downloads": {
            "whisper": st.downloads.status("whisper", size),
            "tts": st.downloads.status("tts", None),
        },
    }


@router.post("/api/voice/download")
def start_download(body: DownloadBody, request: Request, session: SessionDep) -> dict:
    size = body.size or (_whisper_size(session) if body.kind == "whisper" else None)
    request.app.state.downloads.start(body.kind, size if body.kind == "whisper" else None)
    return request.app.state.downloads.status(body.kind, size if body.kind == "whisper" else None)


@router.post("/api/voice/download/cancel")
def cancel_download(body: DownloadBody, request: Request, session: SessionDep) -> dict:
    """Stops a model download; what it had written is deleted."""
    size = body.size or (_whisper_size(session) if body.kind == "whisper" else None)
    size = size if body.kind == "whisper" else None
    request.app.state.downloads.cancel(body.kind, size)
    return request.app.state.downloads.status(body.kind, size)


@router.post("/api/voice/transcribe")
async def transcribe(request: Request, session: SessionDep, lang: str = "auto", purpose: str = "talk") -> dict:
    """`purpose=wake`: listening for the wake phrase, with its own fast model (models.wake_size),
    in the language chosen for it (Settings > Voice), else Lao, Thai or English only."""
    audio = await request.body()
    if not audio:
        raise AppError("AUDIO_EMPTY")
    if len(audio) > MAX_AUDIO_BYTES:
        raise AppError("AUDIO_TOO_LARGE", 413, limit=MAX_AUDIO_BYTES)
    tmp_dir = request.app.state.cfg.data_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".webm", delete=False) as f:
        f.write(audio)
        path = Path(f.name)
    try:
        if purpose == "wake":
            values = settings_router.read_all(session)
            only = values["voice.wake_language"]
            if only == "auto":  # not Chinese for a short "Hello"
                return await run_in_threadpool(
                    request.app.state.wake_whisper.transcribe, str(path), lang, None, WAKE_LANGUAGES
                )
            if only == "lo" and values["voice.whisper_model"] in HF_WHISPER:
                # only BuzzASR writes Lao letters reliably: the model you talk with listens (slower)
                return await run_in_threadpool(request.app.state.whisper.transcribe, str(path), "lo")
            return await run_in_threadpool(request.app.state.wake_whisper.transcribe, str(path), only)
        return await run_in_threadpool(request.app.state.whisper.transcribe, str(path), lang)
    finally:
        path.unlink(missing_ok=True)


def _ready_model(session, model_id: str) -> tuple[Voice, VoiceModel]:
    """A voice model the app may read with: its voice has consent, is ready (an approved
    listening session) and this model is the approved one."""
    model = session.get(VoiceModel, model_id)
    voice = session.get(Voice, model.voice_id) if model else None
    if model is None or voice is None:
        raise AppError("VOICE_MODEL_NOT_FOUND", 404, model_id=model_id)
    voices_service.require_consent(voice)
    if voice.status != "ready" or model.id not in voice_speak.approved_model_ids(session, voice):
        raise AppError("VOICE_NOT_READY", 409, voice_id=voice.id, voice_status=voice.status)
    return voice, model


def fallback_kind(e: AppError) -> str:
    """Why a chosen voice was not used, in a word the app can explain: vram (the GPU ran out of
    memory), timeout, engine (it failed otherwise), not_ready (consent, approval, missing model)."""
    if e.code == "VOICE_ENGINE_FAILED":
        reason = str(e.params.get("reason", "")).lower()
        if "out of memory" in reason or "outofmemory" in reason:
            return "vram"
        return "timeout" if reason == "timeout" else "engine"
    if e.code in ("VOICE_NOT_READY", "VOICE_MODEL_NOT_FOUND", "VOICE_MODEL_INVALID", "VOICE_CONSENT_MISSING"):
        return "not_ready"
    return "other"


@router.post("/api/voice/tts")
async def tts(body: TTSBody, request: Request, session: SessionDep) -> Response:
    """Speech as WAV. With a voice of Voice Studio (chosen per language in Settings, or given):
    that voice; if it is missing, not ready or its engine fails, the current voice instead (Lao:
    MMS-TTS here; Thai and English: the browser, told by TTS_NO_VOICE)."""
    values = settings_router.read_all(session)
    model_id = body.voice or values.get(f"voice.speaker.{body.lang}") or None
    speed = float(values["voice.speed"])
    fallback = None
    kind = ""
    if model_id:
        try:
            voice, model = _ready_model(session, model_id)
            wav, meta = await run_in_threadpool(
                voice_speak.speak,
                request.app.state.cfg.data_dir,
                request.app.state.voice_engines,
                voice,
                model,
                body.text,
                body.lang,
                speed,
            )
            headers = {
                "X-Voice": model.id,
                "X-Voice-Cached": str(meta["cached"]).lower(),
                "X-Voice-Seconds": str(meta["seconds"]),
            }
            return Response(content=wav, media_type="audio/wav", headers=headers)
        except AppError as e:
            fallback, kind = e.code, fallback_kind(e)
            log.warning("Voice %s not used (%s %s); falling back to the current voice", model_id, e.code, e.params)
    if body.lang != "lo":
        raise AppError("TTS_NO_VOICE", 409, lang=body.lang, reason=fallback or "")
    wav = await run_in_threadpool(request.app.state.tts.speak, body.text, speed)
    headers = {"X-Voice": "default"}
    if fallback:
        headers.update({"X-Voice-Fallback": fallback, "X-Voice-Fallback-Kind": kind})
    return Response(content=wav, media_type="audio/wav", headers=headers)
