from fastapi import APIRouter, Request

from .. import __version__

router = APIRouter()


@router.get("/api/health")
def health(request: Request) -> dict:
    """Used by start scripts and the future Electron shell to wait for the backend."""
    return {"ok": True, "version": __version__, "port": request.app.state.port}
