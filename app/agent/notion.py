"""The Notion connector (PHASE12.md item 100; threat model T-16). Importing this module registers
its tools.

Notion sees only the pages the user shared with their own internal integration. Reading is T1
and what comes back is untrusted (taints); writing is T3 (always asks, the dialog shows exactly
what is sent). There is no delete. Requests go only to api.notion.com, with timeouts, no
redirects followed and answers capped.
"""

import re

import httpx

from ..errors import AppError
from .tools import Tool, ToolContext, register

API = "https://api.notion.com/v1"
VERSION = "2022-06-28"  # older versions keep working; this one has search, pages and blocks
TIMEOUT = 15.0
MAX_SEARCH = 10
MAX_BLOCKS = 300  # read from one page
MAX_READ_CHARS = 20_000
MAX_WRITE_CHARS = 20_000
TEXT_CHUNK = 2_000  # Notion's limit for one piece of rich text
BLOCKS_PER_REQUEST = 100
_ID = re.compile(r"([0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12})")


def enabled(cfg) -> bool:
    return bool(cfg.notion_token)


def page_id(raw: str) -> str:
    """A Notion id from an id or a notion.so link (the last 32 hex digits); else NOTION_BAD_ID."""
    found = _ID.findall(raw or "")
    if not found:
        raise AppError("NOTION_BAD_ID", value=(raw or "")[:100])
    h = found[-1].replace("-", "").lower()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


async def call(token: str, method: str, path: str, body: dict | None = None, params: dict | None = None) -> dict:
    headers = {"Authorization": f"Bearer {token}", "Notion-Version": VERSION}
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=False, headers=headers) as c:
            r = await c.request(method, f"{API}{path}", json=body, params=params)
    except httpx.HTTPError as e:
        raise AppError("NOTION_FAILED", reason="notion_network") from e
    if r.status_code == 401:
        raise AppError("NOTION_FAILED", reason="notion_token")
    if r.status_code == 404:
        raise AppError("NOTION_FAILED", reason="notion_not_shared")
    if r.status_code >= 400:
        detail = ""
        try:
            detail = str(r.json().get("message", ""))[:200]
        except ValueError:
            pass
        raise AppError("NOTION_FAILED", reason="notion_http", http=r.status_code, detail=detail)
    return r.json()


# --- Notion text and blocks ------------------------------------------------------------------


def plain(rich: list[dict] | None) -> str:
    return "".join(str(t.get("plain_text", "")) for t in rich or [])


def title_of(obj: dict) -> str:
    if obj.get("object") == "database":
        return plain(obj.get("title")) or "(untitled)"
    for prop in (obj.get("properties") or {}).values():
        if prop.get("type") == "title":
            return plain(prop.get("title")) or "(untitled)"
    return "(untitled)"


PREFIX = {
    "heading_1": "# ",
    "heading_2": "## ",
    "heading_3": "### ",
    "bulleted_list_item": "- ",
    "numbered_list_item": "1. ",
    "to_do": "- [ ] ",
    "quote": "> ",
    "toggle": "> ",
    "callout": "> ",
}


def block_text(b: dict) -> str:
    kind = b.get("type", "")
    data = b.get(kind) or {}
    if kind == "code":
        return f"```{data.get('language', '')}\n{plain(data.get('rich_text'))}\n```"
    if kind == "divider":
        return "---"
    if kind == "child_page":
        return f"[page: {data.get('title', '')}]"
    if kind == "to_do" and data.get("checked"):
        return "- [x] " + plain(data.get("rich_text"))
    text = plain(data.get("rich_text"))
    return PREFIX.get(kind, "") + text if text else ""


def _rich(text: str) -> list[dict]:
    return [
        {"type": "text", "text": {"content": text[i : i + TEXT_CHUNK]}} for i in range(0, len(text), TEXT_CHUNK)
    ] or [{"type": "text", "text": {"content": ""}}]


def markdown_blocks(text: str) -> list[dict]:
    """Simple Markdown (headings, lists, to-dos, quotes, code fences, paragraphs) as Notion blocks."""
    blocks: list[dict] = []
    lines = text.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            lang, code = line[3:].strip() or "plain text", []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            blocks.append({"type": "code", "code": {"language": lang, "rich_text": _rich("\n".join(code))}})
        elif line.strip():
            for prefix, kind in (
                ("### ", "heading_3"),
                ("## ", "heading_2"),
                ("# ", "heading_1"),
                ("- [ ] ", "to_do"),
                ("- [x] ", "to_do"),
                ("- ", "bulleted_list_item"),
                ("* ", "bulleted_list_item"),
                ("> ", "quote"),
            ):
                if line.startswith(prefix):
                    data: dict = {"rich_text": _rich(line[len(prefix) :])}
                    if kind == "to_do":
                        data["checked"] = prefix == "- [x] "
                    blocks.append({"type": kind, kind: data})
                    break
            else:
                m = re.match(r"^\d+[.)]\s+(.*)$", line)
                if m:
                    blocks.append(
                        {"type": "numbered_list_item", "numbered_list_item": {"rich_text": _rich(m.group(1))}}
                    )
                else:
                    blocks.append({"type": "paragraph", "paragraph": {"rich_text": _rich(line)}})
        i += 1
    return [{"object": "block", **b} for b in blocks]


# --- tools ---------------------------------------------------------------------------------


def _obj(**props) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _search_preview(args: dict, ctx: ToolContext) -> dict:
    q = " ".join(args["query"].split())
    return {"query": q, "service": "Notion"}


async def _search(args: dict, ctx: ToolContext) -> str:
    q = _search_preview(args, ctx)["query"]
    data = await call(ctx.config.notion_token, "POST", "/search", {"query": q, "page_size": MAX_SEARCH})
    rows = []
    for r in (data.get("results") or [])[:MAX_SEARCH]:
        rows.append(f"- {title_of(r)} ({r.get('object')}, id {r.get('id')})\n  {r.get('url', '')}")
    return "Notion search results:\n" + "\n".join(rows) if rows else "Nothing in the shared Notion pages matches."


def _read_preview(args: dict, ctx: ToolContext) -> dict:
    return {"page": page_id(args["page"]), "service": "Notion"}


async def _read(args: dict, ctx: ToolContext) -> str:
    pid = _read_preview(args, ctx)["page"]
    token = ctx.config.notion_token
    page = await call(token, "GET", f"/pages/{pid}")
    lines, cursor, seen = [f"# {title_of(page)}", page.get("url", "")], None, 0
    while seen < MAX_BLOCKS:
        params = {"page_size": BLOCKS_PER_REQUEST, **({"start_cursor": cursor} if cursor else {})}
        data = await call(token, "GET", f"/blocks/{pid}/children", params=params)
        for b in data.get("results") or []:
            seen += 1
            text = block_text(b)
            if text:
                lines.append(text)
        cursor = data.get("next_cursor")
        if not data.get("has_more") or not cursor:
            break
    text = "\n".join(lines)
    return text[:MAX_READ_CHARS] + ("\n[cut: the page is longer]" if len(text) > MAX_READ_CHARS else "")


def _content(args: dict) -> str:
    text = args.get("content", "")
    if len(text) > MAX_WRITE_CHARS:
        raise AppError("INVALID_TOOL_ARGS", field="content", reason="length")
    return text


def _create_preview(args: dict, ctx: ToolContext) -> dict:
    title = " ".join(args["title"].split())[:200]
    if not title:
        raise AppError("INVALID_TOOL_ARGS", field="title", reason="length")
    # what will be sent, in full: the approval shows it
    return {"service": "Notion", "parent": page_id(args["parent"]), "title": title, "content": _content(args)}


async def _create(args: dict, ctx: ToolContext) -> str:
    p = _create_preview(args, ctx)
    token = ctx.config.notion_token
    blocks = markdown_blocks(p["content"])
    parent_obj, properties = {"page_id": p["parent"]}, {"title": {"title": _rich(p["title"])}}
    try:
        db = await call(token, "GET", f"/databases/{p['parent']}")
    except AppError:
        db = None  # not a database: a page
    if db:
        name = next((k for k, v in (db.get("properties") or {}).items() if v.get("type") == "title"), "Name")
        parent_obj, properties = {"database_id": p["parent"]}, {name: {"title": _rich(p["title"])}}
    page = await call(
        token,
        "POST",
        "/pages",
        {"parent": parent_obj, "properties": properties, "children": blocks[:BLOCKS_PER_REQUEST]},
    )
    for i in range(BLOCKS_PER_REQUEST, len(blocks), BLOCKS_PER_REQUEST):
        await call(token, "PATCH", f"/blocks/{page['id']}/children", {"children": blocks[i : i + BLOCKS_PER_REQUEST]})
    return f"Created the Notion page {p['title']!r}: {page.get('url', '')}"


def _append_preview(args: dict, ctx: ToolContext) -> dict:
    return {"service": "Notion", "page": page_id(args["page"]), "content": _content(args)}


async def _append(args: dict, ctx: ToolContext) -> str:
    p = _append_preview(args, ctx)
    blocks = markdown_blocks(p["content"])
    for i in range(0, len(blocks), BLOCKS_PER_REQUEST):
        await call(
            ctx.config.notion_token,
            "PATCH",
            f"/blocks/{p['page']}/children",
            {"children": blocks[i : i + BLOCKS_PER_REQUEST]},
        )
    return f"Added {len(blocks)} blocks to the Notion page {p['page']}."


QUERY = {"type": "string", "maxLength": 200}
TITLE = {"type": "string", "maxLength": 200}
REF = {"type": "string", "maxLength": 300, "description": "A Notion page id or its notion.so link"}
CONTENT = {"type": "string", "maxLength": MAX_WRITE_CHARS, "description": "Markdown: headings, lists, quotes, code"}

for tool in (
    Tool("notion_search", "T1", "Search the Notion pages the user shared with this app (titles, ids, links).",
         _obj(query=QUERY), run=_search, preview=_search_preview, timeout=30.0, enabled=enabled),
    Tool("notion_read_page", "T1", "Read the text of one Notion page (by id or link) the user shared with this app.",
         _obj(page=REF), run=_read, preview=_read_preview, timeout=60.0, enabled=enabled),
    Tool("notion_create_page", "T3", "Create a new Notion page under a shared page or database, with a title and "
         "Markdown content. The user must approve.", _obj(parent=REF, title=TITLE, content=CONTENT),
         run=_create, preview=_create_preview, timeout=60.0, enabled=enabled),
    Tool("notion_append", "T3", "Add Markdown content to the end of a shared Notion page. The user must approve.",
         _obj(page=REF, content=CONTENT), run=_append, preview=_append_preview, timeout=60.0, enabled=enabled),
):  # fmt: skip
    register(tool)


async def test_connection(token: str) -> dict:
    """Who the token belongs to (Settings › Connectors › Test connection)."""
    me = await call(token, "GET", "/users/me")
    bot = me.get("bot") or {}
    return {"name": me.get("name") or "", "workspace": bot.get("workspace_name") or ""}
