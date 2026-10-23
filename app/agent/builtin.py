"""The built-in tools (docs/AGENT_THREAT_MODEL.md §4). Importing this module registers them.

T0 read only, inside the allowed folders: list_dir, find_files, read_text_file.
T1 open things for the user (nothing comes back to the model): open_app, open_url,
web_search, youtube_search; youtube_play (the first video's title comes back, untrusted);
web_results (search results come back, untrusted).

Every path is resolved with paths.resolve_in_roots() in preview() (what the dialog shows) and
again in run(), just before acting.
"""

import asyncio
import fnmatch
import hashlib
import ipaddress
import json
import os
import re
import stat
import sys
import webbrowser
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote_plus, urlsplit, urlunsplit

import httpx

from ..errors import AppError
from . import paths
from .tools import Tool, ToolContext, register

MAX_LIST = 500
MAX_FOUND = 200
MAX_VISITED = 50_000
MAX_READ_BYTES = 1_000_000
MAX_URL = 2_000
SEARCH_URL = "https://www.google.com/search?q={}"
YOUTUBE_URL = "https://www.youtube.com/results?search_query={}"
WATCH_URL = "https://www.youtube.com/watch?v={}"
MAX_PAGE_BYTES = 3_000_000
# in the search page's data: the first plain video (playlists, channels and ads use other renderers)
_VIDEO = re.compile(r'"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{11})"')
_TITLE = re.compile(r'"title":\{"runs":\[\{"text":"((?:[^"\\]|\\.){1,300})"')


def _resolve(ctx: ToolContext, raw: str, must_exist: bool = True) -> str:
    return paths.resolve_in_roots(raw, ctx.config.roots, ctx.protected, must_exist)


def _allowed_entry(ctx: ToolContext, full: str) -> bool:
    """A folder entry may be shown or entered only if its real path stays inside the roots
    (symlinks and junctions are followed, never trusted) and outside protected folders."""
    try:
        real = os.path.realpath(full, strict=True)
    except OSError:
        return False
    roots = [os.path.realpath(r) for r in ctx.config.roots]
    return any(paths.is_within(real, r) for r in roots) and not any(paths.is_within(real, f) for f in ctx.protected)


def _is_link(st: os.stat_result) -> bool:
    attrs = getattr(st, "st_file_attributes", 0)
    return stat.S_ISLNK(st.st_mode) or bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _obj(**props) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


PATH = {"type": "string", "maxLength": 1024, "description": "Full path, e.g. E:\\Docs\\notes.txt"}


# --- T0: read only ---------------------------------------------------------------------------


def _list_dir_preview(args: dict, ctx: ToolContext) -> dict:
    real = _resolve(ctx, args["path"])
    if not os.path.isdir(real):
        raise AppError("NOT_A_FOLDER", path=real)
    return {"path": real}


def _list_dir(real: str, ctx: ToolContext) -> str:
    lines, hidden = [], 0
    with os.scandir(real) as it:
        entries = sorted(it, key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
    for e in entries:
        if not _allowed_entry(ctx, e.path):
            hidden += 1
            continue
        if len(lines) >= MAX_LIST:
            lines.append(f"[{len(entries) - MAX_LIST} more not shown]")
            break
        if e.is_dir():
            lines.append(f"[folder] {e.name}")
        else:
            lines.append(f"[file] {e.name} ({e.stat().st_size} bytes)")
    if hidden:
        lines.append(f"[{hidden} links that lead outside the allowed folders are not shown]")
    return f"Folder {real}:\n" + ("\n".join(lines) if lines else "(empty)")


async def _list_dir_run(args: dict, ctx: ToolContext) -> str:
    real = _list_dir_preview(args, ctx)["path"]
    return await asyncio.to_thread(_list_dir, real, ctx)


register(
    Tool(
        "list_dir",
        "T0",
        "List the files and folders in one folder inside the user's allowed folders.",
        _obj(path=PATH),
        run=_list_dir_run,
        preview=_list_dir_preview,
        timeout=20.0,
    )
)


def _find_preview(args: dict, ctx: ToolContext) -> dict:
    pattern = args["pattern"].strip()
    if not pattern or any(c in pattern for c in "\\/:"):
        raise AppError("INVALID_TOOL_ARGS", field="pattern", reason="name_only")
    folder = _resolve(ctx, args["folder"])
    if not os.path.isdir(folder):
        raise AppError("NOT_A_FOLDER", path=folder)
    return {"folder": folder, "query": pattern}


def _find(folder: str, pattern: str, ctx: ToolContext) -> str:
    # A plain word matches anywhere in the name; * and ? work as wildcards. Case does not matter.
    glob = pattern.lower() if any(c in pattern for c in "*?") else f"*{pattern.lower()}*"
    found, visited, stack = [], 0, [folder]
    while stack and len(found) < MAX_FOUND and visited < MAX_VISITED:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for e in entries:
            visited += 1
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            if _is_link(st) or not _allowed_entry(ctx, e.path):
                continue  # links and junctions are never followed while searching
            if fnmatch.fnmatch(e.name.lower(), glob):
                found.append(e.path + ("\\" if e.is_dir(follow_symlinks=False) else ""))
            if e.is_dir(follow_symlinks=False):
                stack.append(e.path)
    note = ""
    if len(found) >= MAX_FOUND or visited >= MAX_VISITED:
        note = "\n[search stopped early: too many files; narrow the folder or the name]"
    return (f"Found {len(found)}:\n" + "\n".join(found) if found else "Nothing found.") + note


async def _find_run(args: dict, ctx: ToolContext) -> str:
    p = _find_preview(args, ctx)
    return await asyncio.to_thread(_find, p["folder"], p["query"], ctx)


register(
    Tool(
        "find_files",
        "T0",
        "Find files and folders by name under a folder inside the user's allowed folders. "
        "`pattern` is part of a name, or a wildcard like *.pdf.",
        _obj(folder=PATH, pattern={"type": "string", "maxLength": 100}),
        run=_find_run,
        preview=_find_preview,
        timeout=30.0,
    )
)


def _read_preview(args: dict, ctx: ToolContext) -> dict:
    real = _resolve(ctx, args["path"])
    if not os.path.isfile(real):
        raise AppError("NOT_A_FILE", path=real)
    size = os.path.getsize(real)
    if size > MAX_READ_BYTES:
        raise AppError("FILE_TOO_LARGE", path=real, limit=MAX_READ_BYTES)
    return {"path": real, "size_bytes": size}


def _decode(data: bytes, real: str) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if b"\x00" in data[:8192]:
        raise AppError("FILE_NOT_TEXT", path=real)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


async def _read_run(args: dict, ctx: ToolContext) -> str:
    real = _read_preview(args, ctx)["path"]
    data = await asyncio.to_thread(lambda: open(real, "rb").read(MAX_READ_BYTES + 1))
    if len(data) > MAX_READ_BYTES:
        raise AppError("FILE_TOO_LARGE", path=real, limit=MAX_READ_BYTES)
    text = _decode(data, real)
    if ctx.read_hashes is not None:  # edit_file may now change this file (while it stays as read)
        ctx.read_hashes[real] = hashlib.sha256(data).hexdigest()
    return text


register(
    Tool(
        "read_text_file",
        "T0",
        "Read a text file (up to 1 MB) inside the user's allowed folders.",
        _obj(path=PATH),
        run=_read_run,
        preview=_read_preview,
        timeout=20.0,
    )
)


# Phase 10: search inside files. Plain text only (no regular expressions, so a pattern cannot
# make the search hang); case does not matter. Binary and large files are skipped.
MAX_MATCHES = 200
MAX_GREP_FILES = 2_000
MAX_GREP_BYTES = 50_000_000  # read in total per search
MAX_LINE_CHARS = 300


def _grep_preview(args: dict, ctx: ToolContext) -> dict:
    text = args["text"]
    if not text.strip():
        raise AppError("INVALID_TOOL_ARGS", field="text", reason="empty")
    names = args.get("names") or "*"
    if any(c in names for c in "\\/:"):
        raise AppError("INVALID_TOOL_ARGS", field="names", reason="name_only")
    folder = _resolve(ctx, args["folder"])
    if not os.path.isdir(folder):
        raise AppError("NOT_A_FOLDER", path=folder)
    return {"folder": folder, "query": text, "names": names}


def _grep(folder: str, text: str, names: str, ctx: ToolContext) -> str:
    needle, glob = text.lower(), names.lower()
    found: list[str] = []
    files = visited = read = 0
    stack = [folder]
    stopped = False
    while stack and not stopped:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for e in entries:
            visited += 1
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            if _is_link(st) or not _allowed_entry(ctx, e.path):
                continue  # links and junctions are never followed while searching
            if e.is_dir(follow_symlinks=False):
                stack.append(e.path)
                continue
            if not fnmatch.fnmatch(e.name.lower(), glob) or st.st_size > MAX_READ_BYTES:
                continue
            if files >= MAX_GREP_FILES or read + st.st_size > MAX_GREP_BYTES or visited >= MAX_VISITED:
                stopped = True
                break
            files += 1
            read += st.st_size
            try:
                with open(e.path, "rb") as f:
                    content = _decode(f.read(MAX_READ_BYTES), e.path)
            except (OSError, AppError):
                continue  # unreadable or not text
            for n, line in enumerate(content.splitlines(), 1):
                if needle in line.lower():
                    found.append(f"{e.path}:{n}: {line.strip()[:MAX_LINE_CHARS]}")
                    if len(found) >= MAX_MATCHES:
                        stopped = True
                        break
            if stopped:
                break
    note = "\n[search stopped early: too many matches or files; narrow the folder, names or text]" if stopped else ""
    if not found:
        return f"Searched {files} files. Nothing found.{note}"
    return f"Searched {files} files. Found {len(found)} lines:\n" + "\n".join(found) + note


async def _grep_run(args: dict, ctx: ToolContext) -> str:
    p = _grep_preview(args, ctx)
    return await asyncio.to_thread(_grep, p["folder"], p["query"], p["names"], ctx)


register(
    Tool(
        "grep_files",
        "T0",
        "Search for text inside the text files under a folder inside the user's allowed folders. "
        "Returns path:line: text for each matching line. `text` is plain text (not a regular "
        "expression), case does not matter; `names` limits the files, e.g. *.md (default all).",
        {
            "type": "object",
            "properties": {
                "folder": PATH,
                "text": {"type": "string", "maxLength": 200},
                "names": {"type": "string", "maxLength": 100, "default": "*"},
            },
            "required": ["folder", "text"],
            "additionalProperties": False,
        },
        run=_grep_run,
        preview=_grep_preview,
        timeout=60.0,
    )
)


# --- T1: open things in the user's own apps ------------------------------------------------


def _start(path: str) -> None:
    """Start a program with no arguments and no shell."""
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606 — a path from the user's own allowlist, no arguments
    else:
        import subprocess

        subprocess.Popen([path], start_new_session=True)  # noqa: S603


def _browse(url: str) -> None:
    webbrowser.open(url, new=2)


def _app_preview(args: dict, ctx: ToolContext) -> dict:
    wanted = args["app"].strip().lower()
    for app in ctx.config.apps:
        if wanted in (app["name"].lower(), app["id"].lower()):
            if not os.path.isfile(app["path"]):
                raise AppError("APP_NOT_ALLOWED", path=app["path"], reason="not_exe")
            return {"app": app["name"], "path": app["path"]}
    raise AppError("APP_NOT_ALLOWED", path=args["app"][:100], reason="not_in_list")


async def _app_run(args: dict, ctx: ToolContext) -> str:
    p = _app_preview(args, ctx)
    await asyncio.to_thread(_start, p["path"])
    return f"Opened {p['app']}."


register(
    Tool(
        "open_app",
        "T1",
        "Open one of the apps the user allowed, by its name. No arguments can be passed to it.",
        _obj(app={"type": "string", "maxLength": 60}),
        run=_app_run,
        preview=_app_preview,
        timeout=15.0,
        taints=False,  # the result names an app from the user's own list
    )
)


def check_url(raw: str) -> str:
    """An http(s) URL that is safe to hand to the browser, normalised; else URL_NOT_ALLOWED."""
    url = raw.strip()
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        parts.port  # noqa: B018 — raises ValueError on a bad port
    except ValueError as e:
        raise AppError("URL_NOT_ALLOWED", url=url[:300], reason="invalid") from e
    if parts.scheme.lower() not in ("http", "https") or not host:
        raise AppError("URL_NOT_ALLOWED", url=url[:300], reason="scheme")
    if parts.username or parts.password:
        raise AppError("URL_NOT_ALLOWED", url=url[:300], reason="credentials")
    if len(url) > MAX_URL or any(ord(c) < 33 for c in url):
        raise AppError("URL_NOT_ALLOWED", url=url[:300], reason="invalid")
    # This PC and the local network (the app's own API, routers, other devices) are off limits.
    if host == "localhost" or host.endswith((".localhost", ".local", ".lan", ".home", ".internal")):
        raise AppError("URL_NOT_ALLOWED", url=url[:300], reason="local")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and not ip.is_global:
        raise AppError("URL_NOT_ALLOWED", url=url[:300], reason="local")
    if ip is None and "." not in host:
        raise AppError("URL_NOT_ALLOWED", url=url[:300], reason="local")  # single-label names: LAN
    return urlunsplit((parts.scheme.lower(), parts.netloc, parts.path, parts.query, parts.fragment))


def _url_preview(args: dict, ctx: ToolContext) -> dict:
    return {"url": check_url(args["url"])}


def _search_preview(template: str):
    def preview(args: dict, ctx: ToolContext) -> dict:
        q = " ".join(args["query"].split())
        if not q:
            raise AppError("INVALID_TOOL_ARGS", field="query", reason="length")
        return {"query": q, "url": template.format(quote_plus(q))}

    return preview


def _opener(preview):
    async def run(args: dict, ctx: ToolContext) -> str:
        url = preview(args, ctx)["url"]
        await asyncio.to_thread(_browse, url)
        return "Opened in the user's browser. Nothing from the page is sent back to you."

    return run


register(
    Tool(
        "open_url",
        "T1",
        "Open a web page (http or https) in the user's browser. The page is not read back to you.",
        _obj(url={"type": "string", "maxLength": MAX_URL}),
        run=_opener(_url_preview),
        preview=_url_preview,
        timeout=15.0,
        taints=False,  # the result is a fixed text
    )
)
for _name, _template, _what in (
    ("web_search", SEARCH_URL, "the web"),
    ("youtube_search", YOUTUBE_URL, "YouTube"),
):
    register(
        Tool(
            _name,
            "T1",
            f"Search {_what} in the user's browser. The results are not read back to you.",
            _obj(query={"type": "string", "maxLength": 300}),
            run=_opener(_search_preview(_template)),
            preview=_search_preview(_template),
            timeout=15.0,
            taints=False,  # the result is a fixed text
        )
    )


def _play_preview(args: dict, ctx: ToolContext) -> dict:
    return {**_search_preview(YOUTUBE_URL)(args, ctx), "first_video": True}


def first_video(page: str) -> tuple[str, str] | None:
    """(video id, title) of the first plain video on a YouTube search page, or None."""
    m = _VIDEO.search(page)
    if not m:
        return None
    title = ""
    t = _TITLE.search(page, m.end(), m.end() + 5_000)
    if t:
        try:
            title = json.loads(f'"{t.group(1)}"')
        except ValueError:
            title = ""
    return m.group(1), title


async def _search_page(url: str) -> str | None:
    """The search page's text; None when YouTube answers with anything else (a consent page, an
    error). No cookies, no redirects followed, the size is capped."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept-Language": "en"}
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=False, headers=headers) as client:
            async with client.stream("GET", url) as r:
                if r.status_code != 200:
                    return None
                data = b""
                async for chunk in r.aiter_bytes():
                    data += chunk
                    if len(data) > MAX_PAGE_BYTES:
                        break
    except httpx.HTTPError:
        return None
    return data.decode("utf-8", errors="replace")


async def _play_run(args: dict, ctx: ToolContext) -> str:
    search = _play_preview(args, ctx)["url"]
    page = await _search_page(search)
    found = first_video(page) if page else None
    if found is None:
        await asyncio.to_thread(_browse, search)
        return "No video could be picked; the YouTube search page was opened instead."
    video_id, title = found
    await asyncio.to_thread(_browse, WATCH_URL.format(video_id))  # the address is built here, not taken from the page
    return f"Opened and playing the first video found: {title or video_id}"


register(
    Tool(
        "youtube_play",
        "T1",
        "Search YouTube and open the first video found in the user's browser, so it starts playing. "
        "Use it when the user wants to play or listen to a song or video. Only the video's title comes back.",
        _obj(query={"type": "string", "maxLength": 300}),
        run=_play_run,
        preview=_play_preview,
        timeout=20.0,
    )
)


# --- spotify_play: the Spotify Web API with the user's own developer app (T-15) ------------

SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_SEARCH_URL = "https://api.spotify.com/v1/search"
SPOTIFY_WEB_TRACK = "https://open.spotify.com/track/{}"
_TRACK_ID = re.compile(r"[0-9A-Za-z]{22}")
_spotify_token: dict[str, tuple[str, float]] = {}  # client id -> (access token, expires at)


def _spotify_on(cfg) -> bool:
    return bool(cfg.spotify_client_id and cfg.spotify_client_secret)


def _spotify_preview(args: dict, ctx: ToolContext) -> dict:
    q = " ".join(args["query"].split())
    if not q:
        raise AppError("INVALID_TOOL_ARGS", field="query", reason="length")
    return {"query": q, "first_track": True}


async def _spotify_access(client: httpx.AsyncClient, cfg) -> str:
    """A client-credentials token (no user account involved), kept until shortly before it expires."""
    import time

    cached = _spotify_token.get(cfg.spotify_client_id)
    if cached and cached[1] > time.monotonic():
        return cached[0]
    r = await client.post(
        SPOTIFY_TOKEN_URL,
        data={"grant_type": "client_credentials"},
        auth=(cfg.spotify_client_id, cfg.spotify_client_secret),
    )
    if r.status_code != 200:
        raise AppError("SPOTIFY_FAILED", reason="spotify_login")
    data = r.json()
    token = str(data.get("access_token", ""))
    if not token:
        raise AppError("SPOTIFY_FAILED", reason="spotify_login")
    _spotify_token[cfg.spotify_client_id] = (token, time.monotonic() + max(60, int(data.get("expires_in", 3600))) - 60)
    return token


async def first_track(cfg, query: str) -> tuple[str, str] | None:
    """(track id, "title - artists") of the first track Spotify finds, or None."""
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
            token = await _spotify_access(client, cfg)
            r = await client.get(
                SPOTIFY_SEARCH_URL,
                params={"q": query, "type": "track", "limit": 1},
                headers={"Authorization": f"Bearer {token}"},
            )
    except httpx.HTTPError as e:
        raise AppError("SPOTIFY_FAILED", reason="spotify_network") from e
    if r.status_code == 401:
        _spotify_token.pop(cfg.spotify_client_id, None)
    if r.status_code != 200:
        raise AppError("SPOTIFY_FAILED", reason="spotify_http", http=r.status_code)
    items = ((r.json().get("tracks") or {}).get("items")) or []
    if not items:
        return None
    track = items[0]
    track_id = str(track.get("id", ""))
    if not _TRACK_ID.fullmatch(track_id):
        return None
    artists = ", ".join(str(a.get("name", "")) for a in track.get("artists") or [])
    name = str(track.get("name", ""))[:200]
    return track_id, f"{name} - {artists[:200]}" if artists else name


def _has_spotify_app() -> bool:
    """Whether the Spotify app is installed (it registers the spotify: links)."""
    if sys.platform != "win32":
        return False
    import winreg

    try:
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "spotify"))
        return True
    except OSError:
        return False


def _open_link(link: str) -> None:
    os.startfile(link)  # noqa: S606 — a spotify:track: link built here from a checked id


async def _spotify_run(args: dict, ctx: ToolContext) -> str:
    q = _spotify_preview(args, ctx)["query"]
    found = await first_track(ctx.config, q)
    if found is None:
        return "Spotify found no track for this search. Nothing was opened."
    track_id, title = found
    # the link is built here from the checked id, never taken from the answer
    if await asyncio.to_thread(_has_spotify_app):
        await asyncio.to_thread(_open_link, f"spotify:track:{track_id}")
    else:
        await asyncio.to_thread(_browse, SPOTIFY_WEB_TRACK.format(track_id))
    return f"Opened in Spotify: {title}"


register(
    Tool(
        "spotify_play",
        "T1",
        "Search Spotify and open the first track found in the user's Spotify app (or the Spotify web "
        "player), for when the user asks to play a song on Spotify. Only the track's title comes back.",
        _obj(query={"type": "string", "maxLength": 300}),
        run=_spotify_run,
        preview=_spotify_preview,
        timeout=25.0,
        enabled=_spotify_on,
    )
)


# --- web_results: search results the model may read and recommend (T-15) -------------------

DDG_URL = "https://html.duckduckgo.com/html/"
MAX_RESULTS = 10  # results read from one search page (an answer can read up to 10 pages)


class _ResultsParser(HTMLParser):
    """Titles, links and snippets from DuckDuckGo's HTML results page."""

    def __init__(self) -> None:
        super().__init__()
        self.items: list[dict] = []
        self._field: str | None = None  # "title" or "snippet" while inside that link

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        if "result__a" in classes:
            self.items.append({"title": "", "url": a.get("href") or "", "snippet": ""})
            self._field = "title"
        elif "result__snippet" in classes and self.items:
            self._field = "snippet"

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._field = None

    def handle_data(self, data: str) -> None:
        if self._field and self.items:
            self.items[-1][self._field] += data


def _result_url(href: str) -> str | None:
    """The real address behind a result link (DuckDuckGo wraps it as /l/?uddg=...); None for
    ads and anything that is not a public http(s) address."""
    if href.startswith("//"):
        href = "https:" + href
    parts = urlsplit(href)
    if parts.hostname and parts.hostname.endswith("duckduckgo.com"):
        if parts.path != "/l/":
            return None  # ads go through /y.js
        href = (parse_qs(parts.query).get("uddg") or [""])[0]
    try:
        return check_url(href)
    except AppError:
        return None


def search_results(page: str) -> list[dict]:
    parser = _ResultsParser()
    parser.feed(page)
    out: list[dict] = []
    for item in parser.items:
        url = _result_url(item["url"])
        if url is None or any(r["url"] == url for r in out):
            continue
        out.append(
            {
                "title": " ".join(item["title"].split())[:200],
                "url": url,
                "snippet": " ".join(item["snippet"].split())[:300],
            }
        )
        if len(out) == MAX_RESULTS:
            break
    return out


def _results_preview(args: dict, ctx: ToolContext) -> dict:
    q = " ".join(args["query"].split())
    if not q:
        raise AppError("INVALID_TOOL_ARGS", field="query", reason="length")
    return {"query": q, "engine": "DuckDuckGo"}


async def _results_page(query: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept-Language": "en"}
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=False, headers=headers) as client:
            r = await client.get(DDG_URL, params={"q": query})
    except httpx.HTTPError as e:
        raise AppError("WEB_SEARCH_FAILED", reason="search_network") from e
    if r.status_code != 200:
        raise AppError("WEB_SEARCH_FAILED", reason="search_http", http=r.status_code)
    return r.text[:MAX_PAGE_BYTES]


async def _results_run(args: dict, ctx: ToolContext) -> str:
    q = _results_preview(args, ctx)["query"]
    results = search_results(await _results_page(q))
    if not results:
        return "No results were found for this search."
    lines = [
        "Search results (from DuckDuckGo). Recommend only links listed here, copied exactly; never make up a link."
    ]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}\n   {r['url']}" + (f"\n   {r['snippet']}" if r["snippet"] else ""))
    return "\n".join(lines)


register(
    Tool(
        "web_results",
        "T1",
        "Search the web and get the results back (titles, links, short text), so you can answer "
        "with links to recommend. Use it when the user asks you to find places, shops, pages or "
        "information. Only the search text is sent.",
        _obj(query={"type": "string", "maxLength": 300}),
        run=_results_run,
        preview=_results_preview,
        timeout=25.0,
    )
)


# --- maps_link: a Google Maps search link for the answer (nothing is sent anywhere) --------

MAPS_URL = "https://www.google.com/maps/search/?api=1&query={}"


def _maps_preview(args: dict, ctx: ToolContext) -> dict:
    q = " ".join(args["query"].split())
    if not q:
        raise AppError("INVALID_TOOL_ARGS", field="query", reason="length")
    return {"query": q, "url": MAPS_URL.format(quote_plus(q))}


async def _maps_run(args: dict, ctx: ToolContext) -> str:
    p = _maps_preview(args, ctx)
    return f"Google Maps search link for {p['query']!r} (give it to the user as it is): {p['url']}"


register(
    Tool(
        "maps_link",
        "T0",
        "Make a Google Maps search link for a place, shop or address, to put in your answer "
        "(e.g. a cat clinic in Vientiane). Nothing is opened or sent; use open_url to open it.",
        _obj(query={"type": "string", "maxLength": 300}),
        run=_maps_run,
        preview=_maps_preview,
        timeout=5.0,
        taints=False,  # the link is built here from the model's own words
    )
)

from . import notion  # noqa: E402,F401 - registers the Notion tools (Phase 12 item 100)

# --- run_python: the model runs Python in the browser sandbox (Phase 12 item 97, T-17) ------

# set at app start: whether Pyodide is downloaded (the tool is offered only then)
python_ready = lambda: False  # noqa: E731


def _python_preview(args: dict, ctx: ToolContext) -> dict:
    code = args["code"]
    if not code.strip():
        raise AppError("INVALID_TOOL_ARGS", field="code", reason="length")
    return {"code": code, "where": "sandbox"}


async def _python_never(args: dict, ctx: ToolContext) -> str:
    raise AppError("PYTHON_NO_BROWSER")  # the loop runs client-side tools through the open app


register(
    Tool(
        "run_python",
        "T0",
        "Run Python code (numpy, pandas, matplotlib) to calculate, analyze data or draw charts. It runs "
        "in a sandbox without files or internet; the chat's attached files are in the working folder. "
        "print() what you need; you get the output back.",
        _obj(code={"type": "string", "maxLength": 20_000}),
        run=_python_never,
        preview=_python_preview,
        timeout=120.0,
        enabled=lambda cfg: python_ready(),
        client_side=True,
    )
)
