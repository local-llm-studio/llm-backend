"""Phone over home Wi-Fi (Phase 14 item 115, T-21): switch, pairing QR code and paired devices.

/api/remote is PC-only (remote_guard refuses it from phones). /pair and /remote-ca.crt answer only
on the phone listener.
"""

import io

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from sqlmodel import select

from ..errors import AppError
from ..models import RemoteDevice
from ..remote_guard import is_remote
from ..services import remote
from . import settings as settings_router
from .deps import SessionDep

router = APIRouter()


def _status(request: Request, session) -> dict:
    server = request.app.state.remote
    devices = session.exec(select(RemoteDevice).order_by(RemoteDevice.created_at)).all()
    return {
        "enabled": bool(settings_router.read_all(session)["remote.enabled"]),
        "running": server.running,
        "url": server.url() if server.running else None,
        "port": server.port,
        "error": server.error,
        "extra_installed": _extra_installed(),
        "ca_fingerprint": remote.ca_fingerprint(request.app.state.cfg.data_dir),
        "devices": [
            {"id": d.id, "name": d.name, "created_at": d.created_at, "last_seen": d.last_seen} for d in devices
        ],
    }


def _extra_installed() -> bool:
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in ("cryptography", "segno"))


def _save(session, enabled: bool) -> None:
    settings_router.write(session, {"remote.enabled": enabled}, [])


@router.get("/api/remote")
def get_remote(request: Request, session: SessionDep) -> dict:
    return _status(request, session)


@router.post("/api/remote/start")
async def start(request: Request, session: SessionDep) -> dict:
    """Turn phone access on (and keep it on after a restart)."""
    _save(session, True)
    await request.app.state.remote.start()
    return _status(request, session)


@router.post("/api/remote/stop")
async def stop(request: Request, session: SessionDep) -> dict:
    _save(session, False)
    await request.app.state.remote.stop()
    return _status(request, session)


@router.post("/api/remote/pairing")
def new_pairing(request: Request) -> dict:
    """A single-use pairing link (5 minutes) and its QR code as SVG."""
    server = request.app.state.remote
    if not server.running:
        raise AppError("REMOTE_OFF", 409)
    import segno

    code, ttl = server.pairing.new_code()
    url = f"{server.url()}/pair?c={code}"
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=6, border=2, dark="#000", light="#fff")
    return {"url": url, "expires_in": ttl, "qr_svg": buf.getvalue().decode()}


@router.delete("/api/remote/devices/{device_id}")
def remove_device(device_id: str, request: Request, session: SessionDep) -> dict:
    device = session.get(RemoteDevice, device_id)
    if device is None:
        raise AppError("NOT_FOUND", 404)
    session.delete(device)
    session.commit()
    return _status(request, session)


@router.get("/pair", include_in_schema=False)
def pair(request: Request, session: SessionDep, c: str = ""):
    """The QR code's link, on the phone: a valid code gives this phone its device key."""
    if not is_remote(request):
        raise AppError("NOT_FOUND", 404)
    if not c or not request.app.state.remote.pairing.use(c):
        return PlainTextResponse(
            "This pairing code is wrong, used or expired. On the PC, make a new QR code and scan it again.",
            status_code=403,
        )
    device, key = remote.add_device(session, request.headers.get("user-agent", ""))
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(
        remote.COOKIE, key, max_age=365 * 24 * 3600, httponly=True, secure=True, samesite="strict", path="/"
    )
    return response


@router.get("/remote-ca.crt", include_in_schema=False)
def ca_certificate(request: Request):
    """The PC's certificate authority, to install on the phone so the page is trusted."""
    if not is_remote(request):
        raise AppError("NOT_FOUND", 404)
    path = remote.ca_path(request.app.state.cfg.data_dir)
    if not path.is_file():
        raise AppError("NOT_FOUND", 404)
    return FileResponse(path, media_type="application/x-x509-ca-cert", filename="local-llm-studio-ca.crt")
