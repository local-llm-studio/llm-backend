"""The sandbox page for previews of HTML/SVG answers (PHASE11.md items 82 and 85, "Sandbox").

The app shows it in <iframe sandbox="allow-scripts"> (no allow-same-origin): its origin is opaque,
so it cannot read the app, its storage or the API (OriginGuard refuses "Origin: null"). Its own
CSP lets the preview run inline scripts and styles but load nothing: no network at all.
The content arrives by postMessage; the page then replaces itself with it.
"""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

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
