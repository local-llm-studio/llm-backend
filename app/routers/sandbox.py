"""The sandbox page for previews of HTML/SVG answers (PHASE11.md items 82 and 85, "Sandbox").

The app shows it in <iframe sandbox="allow-scripts"> (no allow-same-origin): its origin is opaque,
so it cannot read the app, its storage or the API (OriginGuard refuses "Origin: null"). Its own
CSP lets the preview run inline scripts and styles but load nothing: no network at all.
The content arrives by postMessage; the page then replaces itself with it.
"""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse

from ..errors import AppError
from ..services import pyodide as pyodide_service

router = APIRouter()

PREVIEW_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "img-src data: blob:; font-src data:; media-src data: blob:; connect-src 'none'; "
    "form-action 'none'; base-uri 'none'; frame-ancestors 'self'"
)

# Waits for one {"type": "render", "html": "..."} from the app (its parent), then shows it.
PREVIEW_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"></head><body>
<script>
window.addEventListener("message", function (e) {
  if (e.source !== window.parent || !e.data || e.data.type !== "render" || typeof e.data.html !== "string") return;
  document.open();
  document.write(e.data.html);
  document.close();
}, { once: true });
window.parent.postMessage({ type: "sandbox-ready" }, "*");
</script>
</body></html>
"""


def _headers(csp: str) -> dict[str, str]:
    return {
        "Content-Security-Policy": csp,
        "X-Frame-Options": "SAMEORIGIN",  # shown only inside the app
        "Cache-Control": "no-store",
        "Cross-Origin-Resource-Policy": "same-origin",
    }


@router.get("/api/sandbox/preview")
def preview_frame() -> HTMLResponse:
    return HTMLResponse(PREVIEW_PAGE, headers=_headers(PREVIEW_CSP))


# --- Python (item 85): Pyodide in a worker inside the same kind of sandboxed frame -----------

# {app}: this server's own address, named as well as 'self' (the frame's origin is opaque).
# 'unsafe-eval' and 'wasm-unsafe-eval' are what Pyodide needs; the frame can reach nothing else.
PYTHON_CSP = (
    "default-src 'none'; script-src 'self' {app} 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob:; "
    "worker-src blob:; connect-src 'self' {app}; style-src 'unsafe-inline'; img-src data: blob:; "
    "form-action 'none'; base-uri 'none'; frame-ancestors 'self'"
)
PYTHON_PAGE = (Path(__file__).parent / "sandbox_python.html").read_text(encoding="utf-8")
TYPES = {
    ".js": "text/javascript",
    ".wasm": "application/wasm",
    ".json": "application/json",
    ".zip": "application/zip",
}


@router.get("/api/sandbox/python")
def python_frame(request: Request) -> HTMLResponse:
    app = f"{request.url.scheme}://{request.url.netloc}"  # the host OriginGuard already checked
    return HTMLResponse(PYTHON_PAGE, headers=_headers(PYTHON_CSP.format(app=app)))


@router.get("/api/sandbox/python/status")
def python_status(request: Request) -> dict:
    return request.app.state.pyodide.status()


@router.post("/api/sandbox/python/download")
# async: the background task needs the event loop (a plain def runs in a worker thread)
async def python_download(
    request: Request,
) -> dict:
    return request.app.state.pyodide.start()


@router.post("/api/sandbox/python/cancel")
async def python_cancel(request: Request) -> dict:
    """Stops the download (async: the task belongs to the event loop)."""
    request.app.state.pyodide.cancel()
    return request.app.state.pyodide.status()


@router.delete("/api/sandbox/python")
def python_remove(request: Request) -> dict:
    request.app.state.pyodide.remove()
    return request.app.state.pyodide.status()


@router.get("/api/sandbox/pyodide/{name}")
def pyodide_file(name: str, request: Request) -> FileResponse:
    """Pyodide's own files, for the sandbox only: names from the pinned list, nothing else.
    The frame's origin is opaque, so these answers allow any origin (they are public files)."""
    data_dir = request.app.state.cfg.data_dir
    path = pyodide_service.folder(data_dir) / name
    if name not in pyodide_service.allowed_files(data_dir) or not path.is_file():
        raise AppError("PYTHON_NOT_INSTALLED", 404)
    suffix = path.suffix if name.endswith((".js", ".wasm", ".json", ".zip")) else ".whl"
    return FileResponse(
        path,
        media_type=TYPES.get(suffix, "application/octet-stream"),
        headers={
            "Access-Control-Allow-Origin": "*",
            "Cross-Origin-Resource-Policy": "cross-origin",
            "Cache-Control": "public, max-age=31536000, immutable",
        },
    )
