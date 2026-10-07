"""Read chats back from this app's Markdown and HTML files.

Recognised layouts:
- Markdown from Export / chat_logs (exporting.flat_to_markdown):
  "**You** — <time>" and "**AI (<model>)** — <time>" before each message, "---" after it.
- Markdown from Share (share.to_markdown): "**You · <time>**", "**<model> · <time>**", or plain
  "**You**" / "**AI**"; "_Other version N_" blocks are left out.
- HTML from Share (share.to_html): <h1> title, <div class="sys">, and one
  <section class="m user|ai"> per message, with <div class="meta"> and "alt" versions.

The result is the prototype's flat chat ({id, title, created, system, msgs}) so the normal
importer stores it. The id is a hash of the file, so importing the same file twice skips it.
HTML is never stored: message bodies are turned back into Markdown text (the app renders
Markdown without raw HTML), so a crafted file cannot inject markup or scripts.
"""

import hashlib
import re
from html.parser import HTMLParser

from ..errors import AppError

FLAT_LABEL = re.compile(r"^\*\*(You|AI \((?P<model>.*)\))\*\* — (?P<time>.*)$")
SHARE_LABEL = re.compile(r"^\*\*(?P<who>.+?)(?: · (?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}))?\*\*$")
OTHER_VERSION = re.compile(r"^_Other version \d+_$")
META = re.compile(r"^(?P<who>.+?) · (?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2})$")
SYSTEM_PREFIX = "System prompt: "


def file_id(text: str) -> str:
    return "file-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


# ---- Markdown ----


def _label(line: str) -> dict | None:
    m = FLAT_LABEL.match(line)
    if m:
        user = m.group(1) == "You"
        return {"role": "user" if user else "assistant", "model": m.group("model") or "", "time": m.group("time")}
    m = SHARE_LABEL.match(line)
    if m:
        who = m.group("who")
        if who == "You":
            return {"role": "user", "model": "", "time": m.group("time") or ""}
        if m.group("time") or who == "AI":
            return {"role": "assistant", "model": "" if who == "AI" else who, "time": m.group("time") or ""}
    return None


def parse_markdown(text: str) -> dict:
    lines = text.replace("\r\n", "\n").split("\n")
    title, created, system = "", "", ""
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].startswith("# "):
        title = lines[i][2:].strip()
        i += 1
    msgs: list[dict] = []
    current: dict | None = None
    body: list[str] = []
    skipping_alt = False

    def close() -> None:
        if current is None:
            return
        while body and not body[-1].strip():
            body.pop()
        if body and body[-1].strip() == "---":  # the separator after each message
            body.pop()
        while body and not body[-1].strip():
            body.pop()
        while body and not body[0].strip():
            body.pop(0)
        msgs.append({**current, "content": "\n".join(body)})

    for line in lines[i:]:
        # A label starts a message only at the top or right after a separator.
        prev = [ln for ln in body if ln.strip()]
        at_boundary = current is None or (prev and prev[-1].strip() == "---")
        label = _label(line) if at_boundary else None
        if label:
            close()
            current, body, skipping_alt = label, [], False
            continue
        if current is None:
            if line.startswith("> " + SYSTEM_PREFIX):
                system = line[2 + len(SYSTEM_PREFIX) :]
            elif line.startswith("> ") and system:
                system += "\n" + line[2:]
            elif re.match(r"^_\d{4}-\d{2}-\d{2}.*_$", line):
                created = line.strip("_")
            continue
        if OTHER_VERSION.match(line):
            skipping_alt = True
            continue
        if skipping_alt and line.strip() != "---":
            continue
        skipping_alt = False
        body.append(line)
    close()
    if not msgs:
        raise AppError("IMPORT_NOT_A_CHAT")
    return {"id": file_id(text), "title": title, "created": created, "system": system, "msgs": msgs}


# ---- HTML ----

BLOCKS = {"p", "div", "section", "ul", "ol", "table", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6"}


class _ShareParser(HTMLParser):
    """Collects title, system prompt and messages; message HTML becomes Markdown text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.system = ""
        self.msgs: list[dict] = []
        self._in_title = False
        self._in_sys = False
        self._msg: dict | None = None
        self._depth = 0  # section nesting while inside a message
        self._skip = 0  # inside .meta or .alt: not part of the message text
        self._meta_target = False  # the skipped div is .meta (its text is model and time)
        self._meta = ""
        self._out: list[str] = []
        self._list: list[list] = []  # [kind, counter]
        self._pre = False
        self._href: str | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._rows = 0

    # helpers
    def _w(self, s: str) -> None:
        if self._cell is not None:
            self._cell.append(s)
        else:
            self._out.append(s)

    def _nl(self, n: int = 1) -> None:
        text = "".join(self._out)
        have = len(text) - len(text.rstrip("\n"))
        if text.strip():
            self._out.append("\n" * max(0, n - have))

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = (a.get("class") or "").split()
        if self._msg is None:
            if tag == "h1" and not self.title:
                self._in_title = True
            elif tag == "div" and "sys" in cls:
                self._in_sys = True
            elif tag == "section" and "m" in cls:
                self._msg = {"role": "user" if "user" in cls else "assistant"}
                self._depth, self._out, self._meta = 1, [], ""
            return
        if tag == "section":
            self._depth += 1
        if self._skip:
            if tag == "div":
                self._skip += 1
            return
        if tag == "div" and ("meta" in cls or "alt" in cls):
            self._skip = 1
            self._meta_target = "meta" in cls
            return
        if tag in ("p", "blockquote") or tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._nl(2)
            if tag == "blockquote":
                self._w("> ")
            elif tag.startswith("h"):
                self._w("#" * int(tag[1]) + " ")
        elif tag == "br":
            self._w("\n")
        elif tag in ("strong", "b"):
            self._w("**")
        elif tag in ("em", "i"):
            self._w("_")
        elif tag == "code" and not self._pre:
            self._w("`")
        elif tag == "pre":
            self._pre = True
            self._nl(2)
        elif tag == "code" and self._pre:
            lang = next((c[9:] for c in cls if c.startswith("language-")), "")
            self._w(f"```{lang}\n")
        elif tag in ("ul", "ol"):
            self._nl(1 if self._list else 2)
            self._list.append([tag, 0])
        elif tag == "li":
            self._nl(1)
            kind = self._list[-1] if self._list else ["ul", 0]
            kind[1] += 1
            indent = "  " * (len(self._list) - 1)
            self._w(indent + (f"{kind[1]}. " if kind[0] == "ol" else "- "))
        elif tag == "a":
            self._href = a.get("href") or ""
            self._w("[")
        elif tag == "hr":
            self._nl(2)
            self._w("***")
            self._nl(2)
        elif tag == "table":
            self._nl(2)
            self._rows = 0
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if self._msg is None:
            if tag == "h1":
                self._in_title = False
            elif tag == "div":
                self._in_sys = False
            return
        if tag == "section":
            self._depth -= 1
            if self._depth == 0:
                text = _tidy("".join(self._out))
                meta = META.match(self._meta.strip())
                model = time = ""
                if meta:
                    time = meta.group("time")
                    model = "" if meta.group("who") == "You" else meta.group("who")
                self.msgs.append({**self._msg, "content": text, "model": model, "time": time})
                self._msg = None
            return
        if self._skip:
            if tag == "div":
                self._skip -= 1
            return
        if tag in ("strong", "b"):
            self._w("**")
        elif tag in ("em", "i"):
            self._w("_")
        elif tag == "code" and not self._pre:
            self._w("`")
        elif tag == "pre":
            if not "".join(self._out).endswith("\n"):
                self._w("\n")
            self._w("```")
            self._pre = False
            self._nl(2)
        elif tag in ("ul", "ol"):
            if self._list:
                self._list.pop()
            self._nl(2)
        elif tag == "a":
            self._w(f"]({self._href})" if self._href else "]")
            self._href = None
        elif tag in ("td", "th") and self._row is not None and self._cell is not None:
            self._row.append("".join(self._cell).strip().replace("|", "\\|"))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self._w("| " + " | ".join(self._row) + " |\n")
            if self._rows == 0:
                self._w("|" + " --- |" * len(self._row) + "\n")
            self._rows += 1
            self._row = None
        elif tag in ("p", "blockquote") or tag in ("h1", "h2", "h3", "h4", "h5", "h6", "table"):
            self._nl(2)

    def handle_data(self, data):
        if self._msg is None:
            if self._in_title:
                self.title += data
            elif self._in_sys:
                self.system += data
            return
        if self._skip:
            if self._meta_target and self._skip == 1:
                self._meta += data
            return
        if not self._pre:
            data = re.sub(r"\s+", " ", data)
            if not "".join(self._out).strip():
                data = data.lstrip()
        self._w(data)


def _tidy(text: str) -> str:
    """Drop the spaces left by whitespace between tags, outside code blocks."""
    parts = re.split(r"(```.*?```)", text, flags=re.DOTALL)
    for i in range(0, len(parts), 2):
        t = re.sub(r"[ \t]+\n", "\n", parts[i])  # spaces at the end of a line
        t = re.sub(r"(?m)^ (?=\S)", "", t)  # one stray space at the start (list indents are 2+)
        parts[i] = re.sub(r"\n{3,}", "\n\n", t)
    return "".join(parts).strip()


def parse_html(text: str) -> dict:
    p = _ShareParser()
    p.feed(text)
    p.close()
    if not p.msgs:
        raise AppError("IMPORT_NOT_A_CHAT")
    system = p.system.strip()
    if system.startswith(SYSTEM_PREFIX):
        system = system[len(SYSTEM_PREFIX) :]
    return {"id": file_id(text), "title": p.title.strip(), "created": "", "system": system, "msgs": p.msgs}


def parse(text: str, filename: str = "") -> dict | None:
    """A flat chat from Markdown or HTML, or None when the text looks like JSON."""
    name = filename.lower()
    head = text.lstrip()[:200].lower()
    if name.endswith((".html", ".htm")) or head.startswith(("<!doctype html", "<html")):
        return parse_html(text)
    if name.endswith((".md", ".markdown", ".txt")) or not head.startswith(("{", "[")):
        return parse_markdown(text)
    return None
