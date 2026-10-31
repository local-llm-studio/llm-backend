"""Lao pivot translation: status and the explicit model download; one message translated."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

from ..services import chat_tree
from ..translate import deps
from ..voice.models import TRANSLATE_REPO
from .deps import SessionDep

router = APIRouter()

# The pinned MADLAD-400-3B-MT int8 files; shown before the user agrees.
MODEL_BYTES = 2_976_755_501


def _status(request: Request) -> dict:
    return {
        **request.app.state.translator.status(),
        "model": TRANSLATE_REPO,
        "license": "Apache-2.0",
        "size_bytes": MODEL_BYTES,
        "download": request.app.state.downloads.status("translate", None),
    }


@router.get("/api/translate")
def get_status(request: Request) -> dict:
    return _status(request)


@router.post("/api/translate/download")
def download(request: Request) -> dict:
    """Only when the user presses Download (about 3 GB from Hugging Face)."""
    deps.require()
    request.app.state.downloads.start("translate", None)
    return _status(request)


class TranslateBody(BaseModel):
    to: Literal["lo", "th", "en"]


@router.post("/api/messages/{message_id}/translate")
async def translate_message(message_id: str, body: TranslateBody, request: Request, session: SessionDep) -> dict:
    """One message in another language, by the translator on this PC (shown under it, not saved)."""
    message = chat_tree.get_message(session, message_id)
    text = await asyncio.to_thread(request.app.state.translator.translate, message.content, body.to)
    return {"to": body.to, "text": text}
