"""System info (GET /api/system) and restarting the backend."""

import asyncio

from fastapi import APIRouter, Request

from .. import system
from ..errors import AppError

router = APIRouter()


@router.get("/api/system")
def get_system(request: Request) -> dict:
    cfg = request.app.state.cfg
    voice = getattr(request.app.state, "voice_status", None)
    return request.app.state.system_cache.get(lambda: system.snapshot(cfg.data_dir, voice))


@router.post("/api/system/restart")
async def restart(request: Request) -> dict:
    """Settings > Restart backend: stop the server, then start it again (after an update or an
    installed extra). Refused while training or a setup step runs, since they would stop too."""
    state = request.app.state
    if state.training.busy() or state.setup.busy():
        raise AppError("RESTART_BUSY", 409)
    server = getattr(state, "server", None)
    if server is None:  # not started through run() (tests, or another launcher)
        raise AppError("RESTART_UNAVAILABLE", 503)
    state.restart = True
    # answer first, then stop: run() starts the backend again once the lock is free
    asyncio.get_running_loop().call_later(0.5, lambda: setattr(server, "should_exit", True))
    return {"restarting": True}
