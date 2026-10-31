"""System info (GET /api/system)."""

from fastapi import APIRouter, Request

from .. import system

router = APIRouter()


@router.get("/api/system")
def get_system(request: Request) -> dict:
    cfg = request.app.state.cfg
    voice = getattr(request.app.state, "voice_status", None)
    return request.app.state.system_cache.get(lambda: system.snapshot(cfg.data_dir, voice))
