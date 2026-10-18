"""Request origin checks and provider base-URL validation.

The app binds to 127.0.0.1 only. On top of that, every request must carry a Host header
naming this app (blocks DNS rebinding) and, when present, an Origin equal to the app's own
origin (blocks other websites calling the API from the user's browser).
"""

from urllib.parse import urlsplit

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .errors import AppError

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def allowed_hosts(port: int) -> set[str]:
    return {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}


class OriginGuard:
    """Pure ASGI middleware so it also covers streaming responses."""

    def __init__(self, app: ASGIApp, get_port, dev_origin: str = "", extra_hosts: set[str] | None = None):
        self.app = app
        self.get_port = get_port
        self.dev_origin = dev_origin.rstrip("/").lower()
        self.extra_hosts = extra_hosts or set()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or scope.get("lls_remote"):
            # the phone listener's requests were checked by RemoteGuard (Phase 14, T-21)
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        hosts = allowed_hosts(self.get_port()) | self.extra_hosts
        host = headers.get("host", "").lower()
        origin = headers.get("origin", "").rstrip("/").lower()
        origins = {f"http://{h}" for h in hosts}
        if self.dev_origin:
            origins.add(self.dev_origin)
        # The sandbox frame (opaque origin, "Origin: null") may load Pyodide's public files, and
        # nothing else (PHASE11.md "Sandbox").
        sandbox_file = (
            origin == "null"
            and scope.get("method") == "GET"
            and scope.get("path", "").startswith("/api/sandbox/pyodide/")
        )
        if host not in hosts or (origin and origin not in origins and not sandbox_file):
            err = AppError("FORBIDDEN_ORIGIN", 403)
            return await JSONResponse(err.body(), status_code=403)(scope, receive, send)
        await self.app(scope, receive, send)


def validate_base_url(url: str, host_allowlist: list[str]) -> str:
    """Accept http/https URLs on localhost, or on a host listed in HOST_ALLOWLIST (.env).

    Returns the normalised URL (no trailing slash). Raises AppError otherwise.
    """
    url = (url or "").strip()
    try:
        parts = urlsplit(url)
        port = parts.port  # raises ValueError on a bad port
    except ValueError as e:
        raise AppError("INVALID_BASE_URL", url=url) from e
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise AppError("INVALID_BASE_URL", url=url)
    if parts.username or parts.password or parts.query or parts.fragment:
        raise AppError("INVALID_BASE_URL", url=url)
    host = parts.hostname.lower()
    if host not in LOCAL_HOSTS and host not in host_allowlist:
        raise AppError("HOST_NOT_ALLOWED", host=host)
    netloc = f"[{host}]" if ":" in host else host
    if port:
        netloc += f":{port}"
    return f"{parts.scheme}://{netloc}{parts.path.rstrip('/')}"


# The app's pages may load only their own files. Inline styles stay allowed (React sets widths);
# images and audio may also be blob:/data: (attachment previews, read-aloud).
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self' data:; connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)
SECURITY_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
]


class SecurityHeaders:
    """Adds a strict Content-Security-Policy (unless a route set its own) and a few safe headers."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                names = {k.lower() for k, _ in headers}
                if b"content-security-policy" not in names:
                    headers.append((b"content-security-policy", CSP.encode()))
                headers += [(k, v) for k, v in SECURITY_HEADERS if k not in names]
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, with_headers)
