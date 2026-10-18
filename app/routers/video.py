"""Video page (Phase 14 item 118): setup, the list of videos, making one, its file."""

import random

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlmodel import Session, col, select

from ..db import get_engine
from ..errors import AppError
from ..models import Attachment, Video
from ..providers import PROVIDERS, get_provider
from ..services import video as service
from . import settings as settings_router
from .deps import SessionDep

router = APIRouter()


def _row(v: Video) -> dict:
    return {
        "id": v.id,
        "prompt": v.prompt,
        "model_prompt": v.model_prompt,
        "picture": bool(v.image_path),
        "width": v.width,
        "height": v.height,
        "seconds": round(v.frames / service.FPS),
        "steps": v.steps,
        "step": v.step,
        "seed": v.seed,
        "status": v.status,
        "error_code": v.error_code,
        "error_detail": v.error_detail,
        "duration_ms": v.duration_ms,
        "created_at": v.created_at,
        "has_file": bool(v.path),
    }


@router.get("/api/video/status")
def status(request: Request) -> dict:
    data = request.app.state.video_setup.status()
    if not (data["libraries"] and data["model"]):
        # before setup: does this PC fit the model? (the page recommends, or advises against)
        data["machine"] = service.machine_check(request.app.state.cfg.data_dir)
    return data


@router.post("/api/video/setup")
def setup(request: Request) -> dict:
    """Installs the libraries (PyPI and the PyTorch CUDA index) and downloads the model (Hugging
    Face, pinned revision): many gigabytes, only when the user asks."""
    request.app.state.video_setup.start()
    return request.app.state.video_setup.status()


@router.post("/api/video/setup/cancel")
def cancel_setup(request: Request) -> dict:
    request.app.state.video_setup.cancel()
    return request.app.state.video_setup.status()


@router.delete("/api/video/setup")
def remove_setup(request: Request) -> dict:
    request.app.state.video_setup.remove()
    return request.app.state.video_setup.status()


@router.get("/api/videos")
def list_videos(session: SessionDep) -> list[dict]:
    rows = session.exec(select(Video).order_by(col(Video.created_at).desc()).limit(50)).all()
    return [_row(v) for v in rows]


class VideoBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    attachment_id: str | None = None  # a start picture (uploaded with /api/attachments)
    shape: str = "landscape"
    seconds: int = 5
    quality: str = "standard"
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


async def _english(session: Session, text: str) -> str:
    """The prompt in English for the video model, written by the last chat model when it is not
    English already (as for pictures); the text itself when that is not possible."""
    from .images import english_prompt

    values = settings_router.read_all(session)
    name, model = values["chat.last_provider"], values["chat.last_model"]
    if not model or name not in PROVIDERS:
        return text
    try:
        return await english_prompt(get_provider(name, session), model, text)
    except AppError:
        return text


async def _unload_chat_models() -> None:
    """A 16 GB card cannot hold a chat model and the video model together."""
    with Session(get_engine()) as s:
        providers = [get_provider(name, s) for name in PROVIDERS]
    for p in providers:
        try:
            if p.capabilities().can_unload:
                for m in await p.list_loaded():
                    await p.unload(m)
        except AppError:
            continue


@router.post("/api/videos")
async def make_video(body: VideoBody, request: Request, session: SessionDep) -> dict:
    data_dir = request.app.state.cfg.data_dir
    if not (service.libraries_installed(data_dir) and service.model_installed(data_dir)):
        raise AppError("VIDEO_NOT_INSTALLED", 409)
    if body.shape not in service.SIZES:
        raise AppError("INVALID_PARAM", key="shape")
    if body.seconds not in service.SECONDS:
        raise AppError("INVALID_PARAM", key="seconds")
    if body.quality not in service.STEPS:
        raise AppError("INVALID_PARAM", key="quality")
    image_path = None
    if body.attachment_id:
        a = session.get(Attachment, body.attachment_id)
        if a is None or a.kind != "image":
            raise AppError("ATTACHMENT_NOT_FOUND", 404, id=body.attachment_id)
        image_path = a.path
    prompt = body.prompt.strip()
    english = await _english(session, prompt)
    width, height = service.SIZES[body.shape]
    v = Video(
        prompt=prompt,
        model_prompt=english if english != prompt else None,
        image_path=image_path,
        width=width,
        height=height,
        frames=service.frames_for(body.seconds),
        steps=service.STEPS[body.quality],
        seed=body.seed if body.seed is not None else random.randint(0, 2**31 - 1),
    )
    session.add(v)
    session.commit()
    session.refresh(v)
    request.app.state.videos.submit(v.id, before=_unload_chat_models)
    return _row(v)


def _video(session, video_id: str) -> Video:
    v = session.get(Video, video_id)
    if v is None:
        raise AppError("NOT_FOUND", 404)
    return v


@router.get("/api/videos/{video_id}/file")
def video_file(video_id: str, request: Request, session: SessionDep):
    v = _video(session, video_id)
    path = request.app.state.cfg.data_dir / (v.path or "")
    if not v.path or not path.is_file():
        raise AppError("NOT_FOUND", 404)
    return FileResponse(path, media_type="video/mp4", filename=f"video-{v.seed}.mp4")


@router.post("/api/videos/{video_id}/stop")
def stop_video(video_id: str, request: Request, session: SessionDep) -> dict:
    v = _video(session, video_id)
    if v.status in ("queued", "running"):
        request.app.state.videos.stop(video_id)
    session.refresh(v)
    return _row(v)


@router.delete("/api/videos/{video_id}")
def delete_video(video_id: str, request: Request, session: SessionDep) -> dict:
    v = _video(session, video_id)
    if v.status in ("queued", "running"):
        request.app.state.videos.stop(video_id)
    if v.path:
        (request.app.state.cfg.data_dir / v.path).unlink(missing_ok=True)
    session.delete(v)
    session.commit()
    return {"deleted": video_id}
