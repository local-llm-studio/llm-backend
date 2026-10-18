"""Agent browser (Phase 14 item 116, threat model T-22): the agent opens pages, reads them, clicks
and types, in Playwright's Chromium.

- Its own browser, headless, with a fresh context per chat (no saved logins, no cookies from the
  user's own browser). A chat's context closes after IDLE_S without use and when the app stops.
- Only http(s) pages on public addresses: every request is checked (also after redirects and DNS)
  and requests to this PC or the local network are blocked. Downloads, pop-up windows, file
  pickers and permission prompts are refused; JavaScript dialogs are dismissed.
- browser_open (T1) and browser_read (T0) return the page as untrusted text with numbered
  clickable items; their results taint the turn. browser_click and browser_type are T3 (asked
  every time); the dialog shows the item, the text and a screenshot. Typing into password or
  payment fields is refused. The page must not have changed since the approval.
- Chromium is downloaded with Playwright into DATA_DIR/agent/browser-bin (Settings › Agent).
"""

import asyncio
import base64
import ipaddress
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from ..errors import AppError
from .builtin import MAX_URL, _obj, check_url
from .tools import Tool, ToolContext, register

log = logging.getLogger(__name__)

IDLE_S = 900
NAV_TIMEOUT_MS = 30_000
ACTION_TIMEOUT_MS = 10_000
MAX_TEXT = 12_000
MAX_ITEMS = 80
VIEWPORT = {"width": 1280, "height": 800}
SECRET_FIELD = re.compile(r"pass|card|cvv|cvc|iban|otp|pin\b|security.?code", re.IGNORECASE)

_data_dir: Path | None = None


def configure(data_dir: Path) -> None:
    """Called at startup: where Chromium lives (Playwright reads the folder from the environment)."""
    global _data_dir
    _data_dir = data_dir
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(browsers_dir(data_dir))


def browsers_dir(data_dir: Path) -> Path:
    return data_dir / "agent" / "browser-bin"


def playwright_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("playwright") is not None


def chromium_installed() -> bool:
    """Playwright writes INSTALLATION_COMPLETE when a browser finished; a cancelled one has none."""
    if _data_dir is None:
        return False
    folder = browsers_dir(_data_dir)
    return folder.is_dir() and any(
        p.name.startswith(("chromium-", "chromium_headless_shell-")) and (p / "INSTALLATION_COMPLETE").is_file()
        for p in folder.iterdir()
    )


def ready() -> bool:
    return playwright_installed() and chromium_installed()


# --- which addresses the browser may reach -------------------------------------------------

_resolved: dict[str, tuple[float, bool]] = {}


async def public_url(url: str) -> bool:
    """http(s) on a public address (DNS checked, cached a minute); data:, blob: and about: too."""
    scheme = url.split(":", 1)[0].lower()
    if scheme in ("data", "blob", "about"):
        return True
    if scheme not in ("http", "https"):
        return False
    try:
        check_url(url[:MAX_URL])
    except AppError:
        return False
    host = urlsplit(url).hostname or ""
    try:
        ipaddress.ip_address(host)
        return True  # a literal address was checked by check_url
    except ValueError:
        pass
    cached = _resolved.get(host)
    if cached and time.monotonic() - cached[0] < 60:
        return cached[1]
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
        ok = bool(infos) and all(ipaddress.ip_address(i[4][0]).is_global for i in infos)
    except (OSError, ValueError):
        ok = False
    _resolved[host] = (time.monotonic(), ok)
    return ok


# --- one browser, a context per chat ---------------------------------------------------------


@dataclass
class Session:
    context: object
    page: object
    items: list[dict] = field(default_factory=list)
    url: str = ""
    title: str = ""
    screenshot: str = ""  # data URL of the last snapshot (shown in the approval dialog)
    used: float = field(default_factory=time.monotonic)


MARK_ITEMS = """(max) => {
  const sel = 'a[href], button, input, textarea, select, summary, [role=button], [role=link], [onclick]';
  document.querySelectorAll('[data-lls-ref]').forEach((e) => e.removeAttribute('data-lls-ref'));
  const out = [];
  for (const el of document.querySelectorAll(sel)) {
    if (out.length >= max) break;
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    if (r.width < 2 || r.height < 2 || st.visibility === 'hidden' || st.display === 'none') continue;
    const ref = out.length + 1;
    el.setAttribute('data-lls-ref', String(ref));
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    const isField = tag === 'input' || tag === 'textarea' || tag === 'select';
    const label = isField
      ? el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('title') || el.name || ''
      : el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || el.value || '';
    out.push({
      ref, tag, type,
      text: String(label).replace(/\\s+/g, ' ').trim().slice(0, 80),
      href: tag === 'a' ? el.href : '',
      field: isField,
      name: `${el.name || ''} ${el.id || ''}`.trim(),
      autocomplete: (el.getAttribute('autocomplete') || '').toLowerCase(),
    });
  }
  return out;
}"""


class BrowserPool:
    def __init__(self) -> None:
        self._pw = None
        self._browser = None
        self.sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()

    async def _ensure_browser(self):
        if self._browser is not None and self._browser.is_connected():
            return self._browser
        if not ready():
            raise AppError("BROWSER_NOT_INSTALLED", 409)
        from playwright.async_api import async_playwright

        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=True, args=["--disable-extensions"])
        return self._browser

    async def session(self, chat_id: str) -> Session:
        async with self._lock:
            await self._close_idle()
            s = self.sessions.get(chat_id)
            if s is not None:
                s.used = time.monotonic()
                return s
            browser = await self._ensure_browser()
            context = await browser.new_context(
                accept_downloads=False, permissions=[], service_workers="block", viewport=VIEWPORT
            )
            await context.route("**/*", _filter)
            page = await context.new_page()
            # pop-up windows are closed; dialogs dismissed; file pickers left unanswered
            context.on("page", lambda p: asyncio.ensure_future(p.close()))
            page.on("dialog", lambda d: asyncio.ensure_future(d.dismiss()))
            s = Session(context=context, page=page)
            self.sessions[chat_id] = s
            return s

    def get(self, chat_id: str) -> Session | None:
        return self.sessions.get(chat_id)

    async def close(self, chat_id: str) -> None:
        s = self.sessions.pop(chat_id, None)
        if s is not None:
            try:
                await s.context.close()
            except Exception:  # noqa: BLE001 - already gone
                pass

    async def _close_idle(self) -> None:
        for chat_id, s in list(self.sessions.items()):
            if time.monotonic() - s.used > IDLE_S:
                await self.close(chat_id)

    async def shutdown(self) -> None:
        for chat_id in list(self.sessions):
            await self.close(chat_id)
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:  # noqa: BLE001
                pass
        if self._pw is not None:
            try:
                await self._pw.stop()
            except Exception:  # noqa: BLE001
                pass
        self._browser = self._pw = None


POOL = BrowserPool()


async def _filter(route) -> None:
    if await public_url(route.request.url):
        await route.continue_()
    else:
        await route.abort("blockedbyclient")


async def snapshot(s: Session) -> str:
    """Mark the clickable items, keep a screenshot for the dialog, and describe the page."""
    page = s.page
    try:
        await page.wait_for_load_state("domcontentloaded", timeout=ACTION_TIMEOUT_MS)
    except Exception:  # noqa: BLE001 - a slow page is described as it is
        pass
    s.url, s.title = page.url, (await page.title())[:200]
    s.items = await page.evaluate(MARK_ITEMS, MAX_ITEMS)
    text = await page.evaluate("() => (document.body ? document.body.innerText : '')")
    shot = await page.screenshot(type="jpeg", quality=55)
    s.screenshot = "data:image/jpeg;base64," + base64.b64encode(shot).decode()
    text = re.sub(r"\n{3,}", "\n\n", text or "").strip()
    cut = "\n[the rest of the page was cut]" if len(text) > MAX_TEXT else ""
    lines = [f"Page: {s.title}", f"URL: {s.url}", "", "Text:", text[:MAX_TEXT] + cut, ""]
    lines.append("Clickable items (use the number with browser_click or browser_type):")
    for it in s.items:
        kind = it["tag"] + (f" {it['type']}" if it["type"] else "")
        target = f" -> {it['href']}" if it["href"] else ""
        lines.append(f'[{it["ref"]}] {kind} "{it["text"]}"{target}')
    return "\n".join(lines)


# --- tools ----------------------------------------------------------------------------------


def _session_or_fail(ctx: ToolContext) -> Session:
    s = POOL.get(ctx.chat_id)
    if s is None or not s.url:
        raise AppError("BROWSER_NO_PAGE", 409)
    return s


def _item(s: Session, ref) -> dict:
    try:
        n = int(ref)
    except (TypeError, ValueError) as e:
        raise AppError("INVALID_TOOL_ARGS", field="ref", reason="type") from e
    for it in s.items:
        if it["ref"] == n:
            return it
    raise AppError("BROWSER_UNKNOWN_ITEM", ref=n)


def _describe(it: dict) -> str:
    kind = it["tag"] + (f" {it['type']}" if it["type"] else "")
    return f'[{it["ref"]}] {kind} "{it["text"]}"' + (f" -> {it['href']}" if it["href"] else "")


def secret_field(it: dict) -> bool:
    """Password and payment fields are never typed into (T-22)."""
    return (
        it.get("type") == "password"
        or it.get("autocomplete", "").startswith("cc-")
        or "password" in it.get("autocomplete", "")
        or bool(SECRET_FIELD.search(f"{it.get('name', '')} {it.get('text', '')}"))
    )


def _same_page(ctx: ToolContext, s: Session) -> None:
    approved = (ctx.approved_preview or {}).get("page")
    if approved and approved != s.url:
        raise AppError("CHANGED_SINCE_APPROVAL", 409)


def _open_preview(args: dict, ctx: ToolContext) -> dict:
    return {"url": check_url(args["url"])}


async def _open_run(args: dict, ctx: ToolContext) -> str:
    url = check_url(args["url"])
    s = await POOL.session(ctx.chat_id)
    try:
        await s.page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
    except Exception as e:  # noqa: BLE001 - blocked, unreachable or too slow: say so
        raise AppError("BROWSER_FAILED", reason=str(e).splitlines()[0][:200]) from e
    return await snapshot(s)


async def _read_run(args: dict, ctx: ToolContext) -> str:
    s = _session_or_fail(ctx)
    s.used = time.monotonic()
    return await snapshot(s)


def _click_preview(args: dict, ctx: ToolContext) -> dict:
    s = _session_or_fail(ctx)
    it = _item(s, args["ref"])
    return {"page": s.url, "item": _describe(it), "screenshot": s.screenshot}


async def _click_run(args: dict, ctx: ToolContext) -> str:
    s = _session_or_fail(ctx)
    _same_page(ctx, s)
    it = _item(s, args["ref"])
    try:
        await s.page.locator(f'[data-lls-ref="{it["ref"]}"]').first.click(timeout=ACTION_TIMEOUT_MS)
    except Exception as e:  # noqa: BLE001
        raise AppError("BROWSER_FAILED", reason=str(e).splitlines()[0][:200]) from e
    await asyncio.sleep(0.5)
    return await snapshot(s)


def _type_preview(args: dict, ctx: ToolContext) -> dict:
    s = _session_or_fail(ctx)
    it = _item(s, args["ref"])
    if not it["field"]:
        raise AppError("BROWSER_NOT_A_FIELD", ref=it["ref"])
    if secret_field(it):
        raise AppError("BROWSER_SECRET_FIELD", ref=it["ref"])
    return {
        "page": s.url,
        "item": _describe(it),
        "text": args["text"],
        "submit": bool(args.get("submit")),
        "screenshot": s.screenshot,
    }


async def _type_run(args: dict, ctx: ToolContext) -> str:
    s = _session_or_fail(ctx)
    _same_page(ctx, s)
    _type_preview(args, ctx)  # the field is checked again
    loc = s.page.locator(f'[data-lls-ref="{int(args["ref"])}"]').first
    try:
        await loc.fill(args["text"], timeout=ACTION_TIMEOUT_MS)
        if args.get("submit"):
            await loc.press("Enter", timeout=ACTION_TIMEOUT_MS)
            await asyncio.sleep(0.5)
    except Exception as e:  # noqa: BLE001
        raise AppError("BROWSER_FAILED", reason=str(e).splitlines()[0][:200]) from e
    return await snapshot(s)


def _on(cfg) -> bool:
    return bool(getattr(cfg, "browser", False)) and ready()


register(
    Tool(
        "browser_open",
        "T1",
        "Open a web page (http or https) in the agent's own browser and read it: its text and its "
        "numbered clickable items. Use this to look at pages you may then click or type in.",
        _obj(url={"type": "string", "maxLength": MAX_URL}),
        run=_open_run,
        preview=_open_preview,
        timeout=60.0,
        enabled=_on,
    )
)
register(
    Tool(
        "browser_read",
        "T0",
        "Read the page open in the agent's browser again (after it changed): text and numbered items.",
        _obj(),
        run=_read_run,
        timeout=30.0,
        enabled=_on,
    )
)
register(
    Tool(
        "browser_click",
        "T3",
        "Click a numbered item of the page open in the agent's browser. The user is asked first.",
        _obj(ref={"type": "integer", "minimum": 1, "maximum": MAX_ITEMS}),
        run=_click_run,
        preview=_click_preview,
        timeout=60.0,
        enabled=_on,
    )
)
register(
    Tool(
        "browser_type",
        "T3",
        "Type text into a numbered field of the page open in the agent's browser, optionally pressing "
        "Enter. Never for passwords or payment details. The user is asked first.",
        _obj(
            ref={"type": "integer", "minimum": 1, "maximum": MAX_ITEMS},
            text={"type": "string", "maxLength": 2000},
            submit={"type": "boolean"},
        ),
        run=_type_run,
        preview=_type_preview,
        timeout=60.0,
        enabled=_on,
    )
)


# --- Chromium download (Settings › Agent) -----------------------------------------------------


class ChromiumSetup:
    """`python -m playwright install chromium --only-shell` (the headless browser, about 280 MB) into
    DATA_DIR/agent/browser-bin, in a thread. Cancel stops it and deletes the half-made browser."""

    def __init__(self, data_dir: Path, runner=None):
        self.data_dir = data_dir
        self.state = "idle"  # idle | installing | error
        self.error: str | None = None
        self._runner = runner or self._run_playwright
        self._proc: subprocess.Popen | None = None
        self._cancelled = False

    def as_dict(self) -> dict:
        return {
            "playwright": playwright_installed(),
            "chromium": chromium_installed(),
            "state": self.state,
            "error": self.error,
        }

    def _run_playwright(self) -> int:
        env = {**os.environ, "PLAYWRIGHT_BROWSERS_PATH": str(browsers_dir(self.data_dir))}
        proc = subprocess.Popen(
            [sys.executable, "-m", "playwright", "install", "chromium", "--only-shell"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._proc = proc
        try:
            _, err = proc.communicate(timeout=1800)
        except subprocess.TimeoutExpired:
            proc.kill()
            return -1
        if proc.returncode != 0 and not self._cancelled:
            log.warning("Chromium install failed: %s", (err or b"").decode("utf-8", "replace")[-500:])
        return proc.returncode

    def start(self) -> None:
        if not playwright_installed():
            raise AppError("BROWSER_EXTRA_MISSING", 409)
        if self.state == "installing":
            raise AppError("BROWSER_BUSY", 409)
        self.state, self.error, self._cancelled = "installing", None, False

        def work() -> None:
            try:
                code = self._runner()
                if self._cancelled:
                    self._remove_partial()
                    self.state, self.error = "idle", None
                else:
                    self.state, self.error = ("idle", None) if code == 0 else ("error", "BROWSER_INSTALL_FAILED")
            except Exception as e:  # noqa: BLE001
                log.warning("Chromium install failed: %s", e)
                self.state, self.error = "error", "BROWSER_INSTALL_FAILED"
            finally:
                self._proc = None

        threading.Thread(target=work, daemon=True).start()

    def cancel(self) -> None:
        if self.state != "installing":
            return
        self._cancelled = True
        if self._proc is not None:
            self._proc.kill()

    def _remove_partial(self) -> None:
        """Browser folders without INSTALLATION_COMPLETE are what the cancelled download left."""
        folder = browsers_dir(self.data_dir)
        if not folder.is_dir():
            return
        for p in folder.iterdir():
            if p.is_dir() and not (p / "INSTALLATION_COMPLETE").is_file():
                shutil.rmtree(p, ignore_errors=True)
