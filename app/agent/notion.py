"""The Notion connector (threat model T-16). Importing this module registers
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

# blocks whose text can be edited (their rich_text), and property types set from plain text
TEXT_BLOCKS = {
    "paragraph", "heading_1", "heading_2", "heading_3", "bulleted_list_item", "numbered_list_item",
    "to_do", "quote", "toggle", "callout", "code",
}  # fmt: skip
PLAIN_PROPS = {"title", "rich_text", "number", "select", "multi_select", "status", "date", "checkbox", "url", "email",
               "phone_number"}  # fmt: skip
MAX_PROPS = 20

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


def prop_text(p: dict) -> str:
    """A page property as plain text (database rows)."""
    kind = p.get("type", "")
    v = p.get(kind)
    if kind in ("title", "rich_text"):
        return plain(v)
    if kind in ("select", "status"):
        return (v or {}).get("name", "")
    if kind == "multi_select":
        return ", ".join(o.get("name", "") for o in v or [])
    if kind == "date":
        return (v or {}).get("start", "") or ""
    if kind == "checkbox":
        return "yes" if v else "no"
    if kind in ("number", "url", "email", "phone_number"):
        return "" if v is None else str(v)
    return f"({kind})"


def prop_value(kind: str, text: str) -> object:
    """Plain text as a Notion property value of this type; INVALID_TOOL_ARGS when it cannot be."""
    text = text.strip()
    if kind in ("title", "rich_text"):
        return _rich(text)
    if kind in ("select", "status"):
        return {"name": text} if text else None
    if kind == "multi_select":
        return [{"name": n.strip()} for n in text.split(",") if n.strip()]
    if kind == "date":
        if text and not re.fullmatch(r"\d{4}-\d{2}-\d{2}(T[\d:.+\-Z]+)?", text):
            raise AppError("INVALID_TOOL_ARGS", field="value", reason="date")
        return {"start": text} if text else None
    if kind == "checkbox":
        if text.lower() not in ("yes", "no", "true", "false"):
            raise AppError("INVALID_TOOL_ARGS", field="value", reason="checkbox")
        return text.lower() in ("yes", "true")
    if kind == "number":
        try:
            return float(text) if text else None
        except ValueError as e:
            raise AppError("INVALID_TOOL_ARGS", field="value", reason="number") from e
    return text or None  # url, email, phone_number


def diff_text(before: str, after: str) -> str:
    """What changes, for the approval dialog."""
    return "\n".join(
        ["- " + line for line in (before or "(empty)").split("\n")]
        + ["+ " + line for line in (after or "(empty)").split("\n")]
    )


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


async def _find_page(name: str, token: str) -> tuple[str, str]:
    """A page by its title (small models pass a name, not an id): Notion's search, the exact
    title first (any case), else the first page found; not_shared when nothing matches."""
    q = " ".join(name.split())
    data = await call(token, "POST", "/search", {"query": q, "page_size": MAX_SEARCH})
    pages = [r for r in data.get("results") or [] if r.get("object") == "page"]
    if not pages:
        raise AppError("NOTION_FAILED", reason="notion_not_shared")
    best = next((r for r in pages if title_of(r).casefold() == q.casefold()), pages[0])
    return best["id"], title_of(best)


async def _read_preview(args: dict, ctx: ToolContext) -> dict:
    try:
        return {"page": page_id(args["page"]), "service": "Notion"}
    except AppError as e:
        if e.code != "NOTION_BAD_ID":
            raise
    pid, title = await _find_page(args["page"], ctx.config.notion_token)
    return {"page": pid, "title": title, "service": "Notion"}


async def _read(args: dict, ctx: ToolContext) -> str:
    pid = (await _read_preview(args, ctx))["page"]
    token = ctx.config.notion_token
    page = await call(token, "GET", f"/pages/{pid}")
    lines, cursor, seen = [f"# {title_of(page)}", page.get("url", "")], None, 0
    props = [
        f"- {name}: {prop_text(p)}" for name, p in (page.get("properties") or {}).items() if p.get("type") != "title"
    ]
    if props:
        lines += ["Properties:", *props]
    while seen < MAX_BLOCKS:
        params = {"page_size": BLOCKS_PER_REQUEST, **({"start_cursor": cursor} if cursor else {})}
        data = await call(token, "GET", f"/blocks/{pid}/children", params=params)
        for b in data.get("results") or []:
            seen += 1
            text = block_text(b)
            if text:
                # the block's id, so one block can be edited (notion_update_block)
                lines.append(f"{text}  [block {b.get('id')}]" if b.get("id") and b.get("type") in TEXT_BLOCKS else text)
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


def _unchanged(ctx: ToolContext, preview: dict) -> None:
    if ctx.approved_preview is not None and preview != ctx.approved_preview:
        raise AppError("CHANGED_SINCE_APPROVAL")


async def _block_preview(args: dict, ctx: ToolContext) -> dict:
    bid = page_id(args["block"])
    block = await call(ctx.config.notion_token, "GET", f"/blocks/{bid}")
    kind = block.get("type", "")
    if kind not in TEXT_BLOCKS:
        raise AppError("INVALID_TOOL_ARGS", field="block", reason="not_text")
    new = _content(args)
    return {
        "service": "Notion",
        "block": bid,
        "diff": diff_text(plain((block.get(kind) or {}).get("rich_text")), new),
        "kind": kind,
    }


async def _update_block(args: dict, ctx: ToolContext) -> str:
    p = await _block_preview(args, ctx)
    _unchanged(ctx, p)
    await call(
        ctx.config.notion_token, "PATCH", f"/blocks/{p['block']}", {p["kind"]: {"rich_text": _rich(args["content"])}}
    )
    return f"Updated the text of the Notion block {p['block']}."


async def _rename_preview(args: dict, ctx: ToolContext) -> dict:
    pid = page_id(args["page"])
    title = " ".join(args["title"].split())[:200]
    if not title:
        raise AppError("INVALID_TOOL_ARGS", field="title", reason="length")
    page = await call(ctx.config.notion_token, "GET", f"/pages/{pid}")
    return {"service": "Notion", "page": pid, "diff": diff_text(title_of(page), title)}


async def _rename(args: dict, ctx: ToolContext) -> str:
    p = await _rename_preview(args, ctx)
    _unchanged(ctx, p)
    page = await call(ctx.config.notion_token, "GET", f"/pages/{p['page']}")
    name = next((k for k, v in (page.get("properties") or {}).items() if v.get("type") == "title"), "title")
    title = " ".join(args["title"].split())[:200]
    await call(ctx.config.notion_token, "PATCH", f"/pages/{p['page']}", {"properties": {name: {"title": _rich(title)}}})
    return f"Renamed the Notion page {p['page']} to {title!r}."


async def _props_preview(args: dict, ctx: ToolContext) -> dict:
    pid = page_id(args["page"])
    page = await call(ctx.config.notion_token, "GET", f"/pages/{pid}")
    props = page.get("properties") or {}
    before, after = [], []
    for item in args["values"]:
        name, value = item["name"], item["value"]
        if name not in props:
            raise AppError("INVALID_TOOL_ARGS", field="values", reason=f"no property {name[:60]}")
        kind = props[name].get("type", "")
        if kind not in PLAIN_PROPS:
            raise AppError("INVALID_TOOL_ARGS", field="values", reason=f"{kind} cannot be set")
        prop_value(kind, value)  # refuses a value that does not fit before anything is asked
        before.append(f"{name}: {prop_text(props[name])}")
        after.append(f"{name}: {value.strip()}")
    return {"service": "Notion", "page": pid, "diff": diff_text("\n".join(before), "\n".join(after))}


async def _update_props(args: dict, ctx: ToolContext) -> str:
    p = await _props_preview(args, ctx)
    _unchanged(ctx, p)
    page = await call(ctx.config.notion_token, "GET", f"/pages/{p['page']}")
    props = page.get("properties") or {}
    body = {}
    for item in args["values"]:
        kind = props[item["name"]]["type"]
        body[item["name"]] = {kind: prop_value(kind, item["value"])}
    await call(ctx.config.notion_token, "PATCH", f"/pages/{p['page']}", {"properties": body})
    return f"Updated {len(body)} properties of the Notion page {p['page']}."


QUERY = {"type": "string", "maxLength": 200}
TITLE = {"type": "string", "maxLength": 200}
REF = {"type": "string", "maxLength": 300, "description": "A Notion page id or its notion.so link"}
CONTENT = {"type": "string", "maxLength": MAX_WRITE_CHARS, "description": "Markdown: headings, lists, quotes, code"}

for tool in (
    Tool("notion_search", "T1", "Search the Notion pages the user shared with this app (titles, ids, links).",
         _obj(query=QUERY), run=_search, preview=_search_preview, timeout=30.0, enabled=enabled),
    Tool("notion_read_page", "T1", "Read the text of one Notion page the user shared with this app: give its id, its "
         "link or just its title (the page is then searched for by title).",
         _obj(page={"type": "string", "maxLength": 300, "description": "A Notion page id, its link or its title"}),
         run=_read, preview=_read_preview, timeout=60.0, enabled=enabled),
    Tool("notion_create_page", "T3", "Create a new Notion page under a shared page or database, with a title and "
         "Markdown content. The user must approve.", _obj(parent=REF, title=TITLE, content=CONTENT),
         run=_create, preview=_create_preview, timeout=60.0, enabled=enabled),
    Tool("notion_append", "T3", "Add Markdown content to the end of a shared Notion page. The user must approve.",
         _obj(page=REF, content=CONTENT), run=_append, preview=_append_preview, timeout=60.0, enabled=enabled),
    Tool("notion_update_block", "T3", "Replace the text of one text block of a shared Notion page (its id is shown "
         "as [block ...] by notion_read_page). Plain text, no Markdown. The user sees before / after and must approve.",
         _obj(block=REF, content={"type": "string", "maxLength": MAX_WRITE_CHARS}),
         run=_update_block, preview=_block_preview, timeout=60.0, enabled=enabled),
    Tool("notion_rename_page", "T3", "Change the title of a shared Notion page. The user must approve.",
         _obj(page=REF, title=TITLE), run=_rename, preview=_rename_preview, timeout=60.0, enabled=enabled),
    Tool("notion_update_properties", "T3", "Set properties of a row in a shared Notion database (title, text, "
         "number, select, multi-select as 'a, b', status, date YYYY-MM-DD, checkbox yes/no, url, email, phone). "
         "Read the page first for the property names. The user sees before / after and must approve.",
         _obj(page=REF, values={"type": "array", "maxItems": MAX_PROPS, "items": _obj(
             name={"type": "string", "maxLength": 100}, value={"type": "string", "maxLength": 2000})}),
         run=_update_props, preview=_props_preview, timeout=60.0, enabled=enabled),
):  # fmt: skip
    register(tool)


async def test_connection(token: str) -> dict:
    """Who the token belongs to (Settings › Connectors › Test connection)."""
    me = await call(token, "GET", "/users/me")
    bot = me.get("bot") or {}
    return {"name": me.get("name") or "", "workspace": bot.get("workspace_name") or ""}
