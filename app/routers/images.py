"""Image generation (PHASE12.md item 99): setup in Settings, and pictures in a chat."""

import random
import time

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlmodel import Session

from ..db import get_engine
from ..errors import AppError
from ..models import Attachment, Message, now
from ..providers import get_provider
from ..services import attachments as attachment_service
from ..services import chat_tree
from ..services import images as service
from .deps import SessionDep

router = APIRouter()


class DownloadBody(BaseModel):
    model: str = Field(pattern="^(sd15|sdxl-turbo)$")


class ImageBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    negative: str = Field(default="", max_length=500)
    model: str = Field(default="sd15", pattern="^(sd15|sdxl-turbo)$")
    size: int = 512
    steps: int = Field(default=0, ge=0, le=60)  # 0: the model's own default
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


@router.get("/api/images/status")
def image_status(request: Request) -> dict:
    return request.app.state.images.status()


@router.post("/api/images/download")
# async: the background task needs the event loop (a plain def runs in a worker thread)
async def image_download(body: DownloadBody, request: Request) -> dict:
    return request.app.state.images.start(body.model)


@router.delete("/api/images")
def image_remove(request: Request) -> dict:
    request.app.state.images.remove()
    return request.app.state.images.status()


@router.post("/api/chats/{chat_id}/images")
async def make_image(chat_id: str, body: ImageBody, request: Request, session: SessionDep) -> dict:
    """Draw a picture for the prompt: a question and an answer holding the picture."""
    if body.size not in service.SIZES:
        raise AppError("INVALID_PARAM", key="size")
    setup: service.ImageSetup = request.app.state.images
    if setup.lock.locked():
        raise AppError("IMAGE_BUSY", 409)
    data_dir = request.app.state.cfg.data_dir
    if not service.engine_installed(data_dir) or body.model not in service.installed_models(data_dir):
        raise AppError("IMAGE_NOT_INSTALLED", 409)
    chat = chat_tree.get_chat(session, chat_id)
    user = Message(chat_id=chat.id, parent_id=chat.active_leaf_id, role="user", content=body.prompt.strip())
    session.add(user)
    session.flush()
    name = service.MODELS[body.model]["name"]
    reply = Message(chat_id=chat.id, parent_id=user.id, role="assistant", status="streaming", model=name, content="")
    session.add(reply)
    session.flush()
    chat.active_leaf_id, chat.updated_at = reply.id, now()
    session.add(chat)
    session.commit()
    reply_id, provider_name, llm = reply.id, chat.provider, chat.model
    # a small GPU cannot hold the chat model and the picture model together
    if provider_name and llm:
        try:
            provider = get_provider(provider_name, session)
            if provider.capabilities().can_unload:
                await provider.unload(llm)
        except AppError:
            pass
    started = time.monotonic()
    seed = body.seed if body.seed is not None else random.randint(0, 2**31 - 1)
    async with setup.lock:
        try:
            png = await service.generate(
                data_dir, body.model, body.prompt.strip(), body.negative.strip(), body.size, body.steps, seed
            )
            error = None
        except AppError as e:
            png, error = None, e
    with Session(get_engine()) as s:
        msg = s.get(Message, reply_id)
        msg.duration_ms = int((time.monotonic() - started) * 1000)
        if png is not None:
            rel, sha = attachment_service.store(data_dir, png, ".png")
            s.add(Attachment(message_id=reply_id, kind="image", filename=f"image-{seed}.png", mime="image/png",
                             size=len(png), path=rel, sha256=sha))  # fmt: skip
            msg.status, msg.content = "complete", f"{name} · seed {seed}"
        else:
            msg.status, msg.error_code = "error", error.code if error else "IMAGE_FAILED"
        s.add(msg)
        s.commit()
        from .chats import chat_detail

        return chat_detail(s, chat_tree.get_chat(s, chat_id))
