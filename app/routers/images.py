"""Image generation (PHASE12.md item 99): setup in Settings, and pictures in a chat."""

import json
import logging
import random
import re
import time
from pathlib import Path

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


EDIT_WRITER = (
    "The user wants to change a picture. Write a short English description of the NEW picture for "
    "an image generator: keep what the change does not touch, apply the change, as comma-separated "
    "phrases, at most 40 words. Reply with the description only. /no_think"
)


async def edited_prompt(provider, model: str, before: str, change: str) -> str:
    """The description of the changed picture (the earlier prompt plus the change)."""
    try:
        reply = await provider.complete(
            model,
            [
                {"role": "system", "content": EDIT_WRITER},
                {"role": "user", "content": f"Picture: {before[:600]}\nChange: {change[:600]}"},
            ],
            max_tokens=PROMPT_TOKENS,
            think="off",
        )
    except AppError:
        return f"{before}, {change}"
    reply = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S)
    line = next((ln.strip().strip("\"'`*") for ln in reply.splitlines() if ln.strip()), "")
    return line[:500] or f"{before}, {change}"


def _source(session, chat_id: str, attachment_id: str) -> tuple[Path, str]:
    """The earlier picture to edit (it must be one of this chat's pictures) and its prompt."""
    a = session.get(Attachment, attachment_id)
    msg = session.get(Message, a.message_id) if a and a.message_id else None
    if a is None or a.kind != "image" or msg is None or msg.chat_id != chat_id:
        raise AppError("ATTACHMENT_NOT_FOUND", 404, attachment_id=attachment_id)
    m = re.search(r"Prompt: (.+)$", msg.content or "", flags=re.S)
    parent = session.get(Message, msg.parent_id) if msg.parent_id else None
    return Path(a.path), (m.group(1).strip() if m else (parent.content if parent else ""))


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
            think="off",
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
    # Phase 13: change an earlier picture of this chat (its attachment id) instead of starting anew
    edit_of: str | None = Field(default=None, max_length=64)
    strength: float = Field(default=0.6, ge=0.2, le=0.9)


@router.get("/api/images/status")
def image_status(request: Request) -> dict:
    return request.app.state.images.status()


@router.post("/api/images/download")
# async: the background task needs the event loop (a plain def runs in a worker thread)
async def image_download(body: DownloadBody, request: Request) -> dict:
    return request.app.state.images.start(body.model)


@router.post("/api/images/cancel")
async def image_cancel(request: Request) -> dict:
    """Stops the download (async: the task belongs to the event loop)."""
    request.app.state.images.cancel()
    return request.app.state.images.status()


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
    source = _source(session, chat.id, body.edit_of) if body.edit_of else None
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
    if source:
        prompt = f"{source[1]}, {prompt}"  # without a chat model: the earlier prompt and the change
    still_loaded = None  # the chat model, when it could not be taken out of graphics memory
    if provider_name and llm:
        try:
            provider = get_provider(provider_name, session)
            prompt = (
                await edited_prompt(provider, llm, source[1], body.prompt.strip())
                if source
                else await english_prompt(provider, llm, prompt)
            )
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
                data_dir,
                body.model,
                prompt,
                body.negative.strip(),
                body.size,
                body.steps,
                seed,
                init=data_dir / source[0] if source else None,
                strength=body.strength,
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
