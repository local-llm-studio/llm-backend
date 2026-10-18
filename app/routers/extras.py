"""Optional extras: what is installed, and installing one after the user agrees (setup wizard)."""

from fastapi import APIRouter, Request

from .. import extras

router = APIRouter()


def _status(request: Request) -> dict:
    job = request.app.state.installer.job
    return {
        "extras": {
            name: {"installed": extras.installed(name), "packages": e["packages"], "approx_mb": e["approx_mb"]}
            for name, e in extras.EXTRAS.items()
        },
        "job": job.as_dict() if job else None,
    }


@router.get("/api/extras")
def get_extras(request: Request) -> dict:
    return _status(request)


@router.post("/api/extras/{name}/install")
def install(name: str, request: Request) -> dict:
    """Runs pip for the fixed package list of this extra (downloads from PyPI)."""
    request.app.state.installer.start(name)
    return _status(request)


@router.post("/api/extras/cancel")
def cancel(request: Request) -> dict:
    """Stops the running pip install."""
    request.app.state.installer.cancel()
    return _status(request)
