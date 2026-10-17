"""Image generation (PHASE12.md item 99): setup in Settings, and pictures in a chat."""

import json
import logging
import random
import re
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
log = logging.getLogger(__name__)

# Phase 13: the picture models understand English only, so a request in Lao or Thai is first
# turned into an English picture description by the chat's own model (on this PC).
PROMPT_WRITER = (
    "Turn the user's request into a short English description of the picture for an image "
    "generator: the subject, its look and the style, as comma-separated phrases, at most 40 words. "
    "Reply with the description only. /no_think"
)
PROMPT_TOKENS = 600  # reasoning models may think first


async def english_prompt(provider, model: str, text: str) -> str:
    """The request in English for the picture model; the text itself when it is English already
    or the chat model cannot help."""
    if re.fullmatch(r"[\x00-\x7f]*", text):
        return text
    try:
        reply = await provider.complete(
            model,
            [{"role": "system", "content": PROMPT_WRITER}, {"role": "user", "content": text[:1000]}],
            max_tokens=PROMPT_TOKENS,
        )
    except AppError:
        log.warning("Could not write an English picture prompt; drawing the request as written")
        return text
    reply = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S)
    line = next((ln.strip().strip("\"'`*") for ln in reply.splitlines() if ln.strip()), "")
    return line[:500] or text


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
    prompt = body.prompt.strip()
    still_loaded = None  # the chat model, when it could not be taken out of graphics memory
    if provider_name and llm:
        try:
            provider = get_provider(provider_name, session)
            prompt = await english_prompt(provider, llm, prompt)
            # a small GPU cannot hold the chat model and the picture model together
            if provider.capabilities().can_unload:
                await provider.unload(llm)
            else:
                still_loaded = llm
        except AppError:
            still_loaded = llm
    started = time.monotonic()
    seed = body.seed if body.seed is not None else random.randint(0, 2**31 - 1)
    async with setup.lock:
        try:
            png = await service.generate(
                data_dir, body.model, prompt, body.negative.strip(), body.size, body.steps, seed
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
            if prompt != body.prompt.strip():
                msg.content += f"\n\nPrompt: {prompt}"  # what the picture model was given
        else:
            msg.status, msg.error_code = "error", error.code if error else "IMAGE_FAILED"
            params = {**(error.params if error else {}), **({"chat_model": still_loaded} if still_loaded else {})}
            if params:
                # what the picture program said, shown with the error (and in the log)
                msg.error_params_json = json.dumps(params, ensure_ascii=False, default=str)
                log.warning("Picture failed: %s %s", error.code if error else "IMAGE_FAILED", params)
        s.add(msg)
        s.commit()
        from .chats import chat_detail

        return chat_detail(s, chat_tree.get_chat(s, chat_id))
