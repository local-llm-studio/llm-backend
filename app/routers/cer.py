"""CER test routes (Phase 17 item 137). The work is in services/cer.py."""

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel
from sqlmodel import col, select

from ..errors import AppError
from ..models import CerRun, Voice
from ..services import cer as service
from ..voice.models import WHISPER_SIZES, is_downloaded, model_dir
from .deps import SessionDep

router = APIRouter()


class CerBody(BaseModel):
    model: str
    language: Literal["", "lo", "th", "en"] = ""


def _voice(session, voice_id: str) -> Voice:
    voice = session.get(Voice, voice_id)
    if voice is None:
        raise AppError("VOICE_NOT_FOUND", 404, voice_id=voice_id)
    return voice


@router.get("/api/voices/{voice_id}/cer")
def list_runs(voice_id: str, request: Request, session: SessionDep) -> dict:
    voice = _voice(session, voice_id)
    runs = session.exec(select(CerRun).where(CerRun.voice_id == voice_id).order_by(col(CerRun.created_at).desc()))
    progress = request.app.state.cer.progress
    return {
        "takes": len(service.takes_for(session, voice, None)),
        "runs": [service.run_dict(r) for r in runs],
        "progress": progress.to_dict() if progress and progress.voice_id == voice_id else None,
    }


@router.post("/api/voices/{voice_id}/cer")
async def start(voice_id: str, body: CerBody, request: Request, session: SessionDep) -> dict:
    voice = _voice(session, voice_id)
    if body.model not in WHISPER_SIZES:
        raise AppError("INVALID_SETTING", key="model")
    if not is_downloaded(model_dir(request.app.state.cfg.data_dir / "models", "whisper", body.model)):
        raise AppError("VOICE_MODEL_MISSING", 409, kind="whisper", size=body.model)
    run = request.app.state.cer.start(session, request.app.state.cfg.data_dir, voice, body.model, body.language or None)
    return service.run_dict(run)


@router.post("/api/voices/cer/cancel")
def cancel(request: Request) -> dict:
    request.app.state.cer.cancel()
    return {"cancelled": True}


@router.delete("/api/voices/cer/{run_id}")
def delete(run_id: str, session: SessionDep) -> dict:
    run = session.get(CerRun, run_id)
    if run is None:
        raise AppError("CER_NOT_FOUND", 404, run_id=run_id)
    session.delete(run)
    session.commit()
    return {"deleted": run_id}
