"""Share a chat as a file: a self-contained HTML page or Markdown. No links, no uploads.

HTML safety: message text goes through markdown-it with raw HTML disabled, so any HTML in a
message is escaped; only http/https/mailto links are kept; images become links (the file makes
no request when opened); a Content-Security-Policy meta tag blocks scripts and remote loads
as a second line of defence. Light/dark follows the viewer's system.
"""

import base64
import html
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from markdown_it import MarkdownIt
from sqlmodel import Session

from ..errors import AppError
from ..models import Chat, Message
from ..routers import attachments as attachments_router
from . import attachments as attachment_service
from . import chat_tree, exporting, redact

ALLOWED_SCHEMES = ("http://", "https://", "mailto:")


@dataclass
class ShareOptions:
    format: str = "html"  # "html" | "md"
    scope: str = "all"  # "all" | "selected"
    message_ids: list[str] = field(default_factory=list)
    include_system: bool = False
    include_versions: bool = False
    show_meta: bool = True
    redact: bool = True
    # Attachments: images stay out unless asked for; then camera data (EXIF, GPS…) is removed.
    include_images: bool = False
    strip_image_metadata: bool = True


def _markdown_renderer() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable(["table", "strikethrough"])
    md.validateLink = lambda url: url.strip().lower().startswith(ALLOWED_SCHEMES)  # type: ignore[method-assign]

    def image_as_link(self, tokens, idx, options, env):
        token = tokens[idx]
        src = token.attrGet("src") or ""
        alt = html.escape(token.content or src)
        return f'<a href="{html.escape(src, quote=True)}" rel="noopener noreferrer">{alt}</a>'

    def link_open(self, tokens, idx, options, env):
        tokens[idx].attrSet("rel", "noopener noreferrer")
        return self.renderToken(tokens, idx, options, env)

    md.add_render_rule("image", image_as_link)
    md.add_render_rule("link_open", link_open)
    return md


_md = _markdown_renderer()


@dataclass
class Entry:
    message: Message
    alternatives: list[Message]  # other versions, when requested
    files: list = field(default_factory=list)  # attachments of a user message


def select_entries(session: Session, chat: Chat, opts: ShareOptions) -> list[Entry]:
    path = [m for m in chat_tree.path_to(session, chat.active_leaf_id) if m.role in ("user", "assistant")]
    if opts.scope == "selected":
        wanted = set(opts.message_ids)
        path = [m for m in path if m.id in wanted]
        if not path:
            raise AppError("NOTHING_SELECTED")
    entries = []
    for m in path:
        alts = [s for s in chat_tree.siblings(session, m) if s.id != m.id] if opts.include_versions else []
        entries.append(Entry(m, [a for a in alts if a.content]))
    files = attachments_router.for_messages(session, [e.message.id for e in entries if e.message.role == "user"])
    for e in entries:
        e.files = files.get(e.message.id, [])
    return entries


def _image_uri(a, data_dir: Path | None, opts: ShareOptions) -> str | None:
    if data_dir is None or not (data_dir / a.path).is_file():
        return None
    data = (data_dir / a.path).read_bytes()
    if opts.strip_image_metadata:
        data = attachment_service.strip_metadata(data, a.mime)
    return f"data:{a.mime};base64,{base64.b64encode(data).decode('ascii')}"


def _clean(text: str, opts: ShareOptions) -> str:
    return redact.redact(text) if opts.redact else text


def _time(m: Message) -> str:
    dt = m.created_at if m.created_at.tzinfo else m.created_at.replace(tzinfo=UTC)
    return dt.strftime("%Y-%m-%d %H:%M")


def _meta(m: Message) -> str:
    who = "You" if m.role == "user" else (m.model or "AI")
    return f"{who} · {_time(m)}"


def to_markdown(chat: Chat, entries: list[Entry], opts: ShareOptions) -> str:
    out = [f"# {_clean(chat.title, opts) or 'Chat'}", ""]
    if opts.include_system and chat.system_prompt.strip():
        out += ["> System prompt: " + _clean(chat.system_prompt, opts).replace("\n", "\n> "), ""]
    for e in entries:
        m = e.message
        label = f"**{_meta(m)}**" if opts.show_meta else ("**You**" if m.role == "user" else "**AI**")
        out += [label, "", _clean(m.content, opts), ""]
        if e.files:
            out += [f"_Attached: {', '.join(_clean(a.filename, opts) for a in e.files)}_", ""]
        for i, alt in enumerate(e.alternatives, 1):
            out += [f"_Other version {i}_", "", _clean(alt.content, opts), ""]
        out += ["---", ""]
    return "\n".join(out)


CSS = """
:root{--bg:#eef1f4;--panel:#fff;--ink:#16222e;--mute:#5d6e7e;--line:#d5dce3;--acc:#2b50c8;--me:#e9eef6;--code:#101a24;--codeink:#d7e3ee}
@media (prefers-color-scheme:dark){:root{--bg:#0f161d;--panel:#16202a;--ink:#e3ebf2;--mute:#8da0b2;--line:#27343f;--acc:#8ea2ff;--me:#1d2b38;--code:#0a1016}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Noto Sans","Noto Sans Thai","Noto Sans Lao","Segoe UI",system-ui,sans-serif}
main{max-width:820px;margin:0 auto;padding:24px 16px;display:flex;flex-direction:column;gap:14px}
h1{font-size:20px;margin:0 0 4px}
.m{max-width:760px;padding:10px 14px;border-radius:10px;overflow-wrap:anywhere}
.user{align-self:flex-end;background:var(--me)}
.ai{background:var(--panel);border:1px solid var(--line)}
.meta{color:var(--mute);font-size:12px;margin-top:6px}
.sys{border-left:3px solid var(--line);padding-left:10px;color:var(--mute);white-space:pre-wrap}
.alt{border-top:1px dashed var(--line);margin-top:10px;padding-top:8px}
.alt>.meta{margin:0 0 4px}
pre{background:var(--code);color:var(--codeink);border-radius:6px;padding:10px 12px;overflow:auto;font:13px/1.5 Consolas,"Cascadia Mono",monospace}
code{font-family:Consolas,"Cascadia Mono",monospace}
:not(pre)>code{background:var(--me);border-radius:4px;padding:0 4px}
img{max-width:100%;border-radius:6px;margin-top:6px;display:block}
a{color:var(--acc)}
table{border-collapse:collapse}td,th{border:1px solid var(--line);padding:4px 8px}
blockquote{border-left:3px solid var(--line);margin:0;padding-left:10px;color:var(--mute)}
footer{color:var(--mute);font-size:12px;text-align:center;margin-top:12px}
"""

CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src {img}; base-uri 'none'; form-action 'none'"


def _render(text: str, opts: ShareOptions) -> str:
    return _md.render(_clean(text, opts))


def _files_html(e: Entry, opts: ShareOptions, data_dir: Path | None) -> str:
    out = []
    for a in e.files:
        uri = _image_uri(a, data_dir, opts) if a.kind == "image" and opts.include_images else None
        if uri:
            out.append(f'<img src="{html.escape(uri, quote=True)}" alt="{html.escape(_clean(a.filename, opts))}">')
        else:
            out.append(f'<div class="meta">Attached: {html.escape(_clean(a.filename, opts))}</div>')
    return "".join(out)


def to_html(chat: Chat, entries: list[Entry], opts: ShareOptions, data_dir: Path | None = None) -> str:
    esc = html.escape
    title = esc(_clean(chat.title, opts) or "Chat")
    csp = CSP.format(img="data:" if opts.include_images else "'none'")  # embedded images only
    parts = [
        "<!DOCTYPE html>",
        '<html lang="und"><head><meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{csp}">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta name="color-scheme" content="light dark">',
        f"<title>{title}</title><style>{CSS}</style></head><body><main>",
        f"<h1>{title}</h1>",
    ]
    if opts.include_system and chat.system_prompt.strip():
        parts.append(f'<div class="sys">System prompt: {esc(_clean(chat.system_prompt, opts))}</div>')
    for e in entries:
        m = e.message
        cls = "user" if m.role == "user" else "ai"
        body = _render(m.content, opts)
        meta = f'<div class="meta">{esc(_meta(m))}</div>' if opts.show_meta else ""
        alts = "".join(
            f'<div class="alt"><div class="meta">Other version {i}</div>{_render(a.content, opts)}</div>'
            for i, a in enumerate(e.alternatives, 1)
        )
        parts.append(f'<section class="m {cls}">{body}{_files_html(e, opts, data_dir)}{alts}{meta}</section>')
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    parts.append(f"<footer>Exported from Local LLM Studio · {stamp}</footer></main></body></html>")
    return "\n".join(parts)


def build(session: Session, chat: Chat, opts: ShareOptions, data_dir: Path | None = None) -> dict:
    if opts.format not in ("html", "md"):
        raise AppError("INVALID_FORMAT", format=opts.format)
    entries = select_entries(session, chat, opts)
    name = exporting.safe_filename(chat.title)
    if opts.format == "md":
        return {"filename": f"{name}.md", "mime": "text/markdown", "content": to_markdown(chat, entries, opts)}
    return {"filename": f"{name}.html", "mime": "text/html", "content": to_html(chat, entries, opts, data_dir)}
