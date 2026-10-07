"""Voice: status, explicit model downloads, transcription and Lao text-to-speech."""

import tempfile
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ..errors import AppError
from . import settings as settings_router
from .deps import SessionDep

router = APIRouter()

MAX_AUDIO_BYTES = 25 * 1024 * 1024


class TTSBody(BaseModel):
    text: str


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


@router.post("/api/voice/transcribe")
async def transcribe(request: Request, lang: str = "auto") -> dict:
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
        return await run_in_threadpool(request.app.state.whisper.transcribe, str(path), lang)
    finally:
        path.unlink(missing_ok=True)


@router.post("/api/voice/tts")
async def tts(body: TTSBody, request: Request) -> Response:
    """Lao speech as WAV. Thai and English are spoken by the browser."""
    wav = await run_in_threadpool(request.app.state.tts.speak, body.text)
    return Response(content=wav, media_type="audio/wav")
