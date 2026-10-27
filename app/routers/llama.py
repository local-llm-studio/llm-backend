"""Settings › My AI: the built-in engine (llama.cpp's llama-server) for chats with a My AI."""

from fastapi import APIRouter, Request

from ..services import myai as myai_service
from .deps import SessionDep

router = APIRouter()


@router.get("/api/llama/status")
def llama_status(request: Request) -> dict:
    return request.app.state.llama.status()


@router.get("/api/llama/models")
def llama_models(session: SessionDep) -> list[dict]:
    """The trained My AI files the built-in engine can run (Compare and Evaluate offer them)."""
    return myai_service.builtin_models(session)


@router.post("/api/llama/download")
# async: the background task needs the event loop (a plain def runs in a worker thread)
async def llama_download(request: Request) -> dict:
    return request.app.state.llama.start_download()


@router.post("/api/llama/cancel")
async def llama_cancel(request: Request) -> dict:
    request.app.state.llama.cancel()
    return request.app.state.llama.status()


@router.post("/api/llama/stop")
def llama_stop(request: Request) -> dict:
    """Stop the running server now (frees its GPU memory); the next message starts it again."""
    request.app.state.llama.stop()
    return request.app.state.llama.status()


@router.delete("/api/llama")
def llama_remove(request: Request) -> dict:
    request.app.state.llama.remove()
    return request.app.state.llama.status()
