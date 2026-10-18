"""OCR setup (Phase 14 item 114): status, language files, and opening the Tesseract installer."""

from fastapi import APIRouter, Request

from ..services import ocr

router = APIRouter()


def _status(request: Request) -> dict:
    data_dir = request.app.state.cfg.data_dir
    exe = ocr.find_tesseract(request.app.state.ocr_path())
    return {
        "tesseract": str(exe) if exe else None,
        "languages": ocr.languages_ready(data_dir),
        "needed": list(ocr.LANGUAGES),
        "pdf": ocr.pdf_extra_installed(),
        "ready": ocr.ready(),
        "setup": request.app.state.ocr_setup.as_dict(),
        "installer_mb": round(ocr.INSTALLER["bytes"] / 1024**2),
        "languages_mb": round(sum(size for _, size in ocr.LANGUAGES.values()) / 1024**2),
    }


@router.get("/api/ocr")
def get_ocr(request: Request) -> dict:
    return _status(request)


@router.post("/api/ocr/languages")
def download_languages(request: Request) -> dict:
    """Downloads the pinned Lao, Thai and English language files (GitHub) after the user asks."""
    request.app.state.ocr_setup.download_languages()
    return _status(request)


@router.post("/api/ocr/install")
def install_tesseract(request: Request) -> dict:
    """Downloads the pinned Tesseract installer and opens it; the user finishes it in its window."""
    request.app.state.ocr_setup.install_tesseract()
    return _status(request)


@router.post("/api/ocr/cancel")
def cancel(request: Request) -> dict:
    request.app.state.ocr_setup.cancel()
    return _status(request)
