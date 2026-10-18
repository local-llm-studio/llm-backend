"""The phone listener's gate (Phase 14 item 115, threat model T-21).

Requests that arrive on the phone listener (its port, on the PC's network address) must:
- name that address in Host (and in Origin, when present): no DNS rebinding, no other sites;
- carry a valid device key cookie, except /pair (the QR code's link) and /remote-ca.crt;
- be something a phone may do (remote.allowed): the rest is PC_ONLY (403).
They are marked in the scope (`lls_remote`), so OriginGuard leaves them to this gate and routers
can refuse what only the PC may do (Agent mode, for one). Requests on 127.0.0.1 are unchanged.
"""

from starlette.responses import JSONResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .errors import AppError
from .services import remote

OPEN_PATHS = {"/pair", "/remote-ca.crt"}


def is_remote(scope_or_request) -> bool:
    scope = getattr(scope_or_request, "scope", scope_or_request)
    return bool(scope.get("lls_remote"))


class RemoteGuard:
    def __init__(self, app: ASGIApp, get_remote):
        self.app = app
        self.get_remote = get_remote  # -> RemoteServer | None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        server = self.get_remote()
        local = scope.get("server") or ("", 0)
        if scope["type"] not in ("http", "websocket") or server is None or not server.ip or local[1] != server.port:
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        here = f"{server.ip}:{server.port}"
        origin = headers.get("origin", "").rstrip("/").lower()
        if headers.get("host", "").lower() != here or (origin and origin != f"https://{here}"):
            return await self._refuse(scope, receive, send, AppError("FORBIDDEN_ORIGIN", 403))
        scope["lls_remote"] = True
        path = scope.get("path", "")
        if path in OPEN_PATHS:
            return await self.app(scope, receive, send)
        cookies = _cookies(headers.get("cookie", ""))
        device = server.devices.check(cookies.get(remote.COOKIE))
        if device is None:
            if not path.startswith("/api/"):
                # a page: say what to do instead of a bare error
                return await PlainTextResponse(
                    "This phone is not paired. On the PC, open Settings > Phone over Wi-Fi and scan the QR code.",
                    status_code=401,
                )(scope, receive, send)
            return await self._refuse(scope, receive, send, AppError("REMOTE_NOT_PAIRED", 401))
        scope["lls_device"] = device.id
        if not remote.allowed(scope.get("method", "GET"), path):
            return await self._refuse(scope, receive, send, AppError("REMOTE_PC_ONLY", 403))
        await self.app(scope, receive, send)

    @staticmethod
    async def _refuse(scope, receive, send, err: AppError) -> None:
        await JSONResponse(err.body(), status_code=err.status)(scope, receive, send)


def _cookies(header: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in header.split(";"):
        name, _, value = part.strip().partition("=")
        if name:
            out[name] = value
    return out
