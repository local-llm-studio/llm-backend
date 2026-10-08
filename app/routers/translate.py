"""Lao pivot translation: status and the explicit model download (Phase 7 item 37)."""

from fastapi import APIRouter, Request

from ..translate import deps
from ..voice.models import TRANSLATE_REPO

router = APIRouter()

# The pinned MADLAD-400-3B-MT int8 files (checked 2026-10-08); shown before the user agrees.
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
