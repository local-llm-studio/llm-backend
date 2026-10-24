"""Skills and plugins (PHASE13.md items 101-102; threat model T-19).

A skill is text: a SKILL.md with `name` and `description` in its front matter and instructions in
its body. When a chat has enabled skills, one short call to the chat's own model picks the skill
that fits the message (or none); `/name` at the start of the message picks it directly. The skill
is added to the system message. Nothing in a skill or plugin runs; imported files that are not
text are listed as ignored and never stored.
"""

import io
import json
import logging
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from ..errors import AppError
from ..providers.base import Provider

log = logging.getLogger(__name__)

NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
MAX_DESCRIPTION = 1024
MAX_BODY = 20_000
MAX_SKILLS = 200
MAX_UPLOAD = 5 * 1024 * 1024  # a .md or .zip file
MAX_ENTRIES = 500  # files in a zip
MAX_TEXT_FILE = 512 * 1024  # one text file inside a zip (uncompressed)
TEXT_EXT = {".md", ".txt", ".markdown"}
CHOOSE_TOKENS = 512  # reasoning models think first
CHOOSE_LIST = 50  # skills offered to the choice call
NONE = "NONE"

CHOOSE_PROMPT = (
    "You decide whether one of the user's skills fits their message. A skill is a set of "
    "instructions for one kind of task. Skills:\n{skills}\n\n"
    "Reply with one line only: the name of the one skill that clearly fits the message, or exactly "
    + NONE
    + ". Greetings, small talk and questions no skill is about need "
    + NONE
    + "."
)


@dataclass
class SkillText:
    name: str
    description: str
    body: str
    references: list[str] = field(default_factory=list)  # extra text files added to the body


@dataclass
class PluginText:
    name: str
    description: str
    version: str
    skills: list[SkillText]
    prompts: list[tuple[str, str]]  # (title, text) from commands/*.md
    ignored: list[str]


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return s[:64].strip("-")


def front_matter(text: str) -> tuple[dict[str, str], str]:
    """Simple `key: value` front matter between --- lines (no YAML library: nothing is evaluated).
    Folded (`>`/`|`) values take the indented lines that follow."""
    text = text.lstrip("﻿").replace("\r\n", "\n")
    m = re.match(r"^---\n(.*?)\n---[ \t]*(?:\n|$)", text, flags=re.S)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    key = None
    for line in m.group(1).split("\n"):
        kv = re.match(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$", line)
        if kv and not line.startswith((" ", "\t")):
            key, value = kv.group(1).lower(), kv.group(2).strip()
            meta[key] = "" if value in (">", "|", ">-", "|-") else value.strip("\"'")
        elif key and line.strip():
            meta[key] = f"{meta[key]} {line.strip()}".strip()
    return meta, text[m.end() :]


def parse_skill(text: str, fallback_name: str = "") -> SkillText:
    """A SKILL.md (or any .md with front matter). Raises SKILL_INVALID."""
    meta, body = front_matter(text)
    name = slug(meta.get("name") or fallback_name)
    description = " ".join((meta.get("description") or "").split())
    body = body.strip()
    if not name or not NAME.match(name):
        raise AppError("SKILL_INVALID", 400, reason="skill_name")
    if not description:
        raise AppError("SKILL_INVALID", 400, reason="skill_description", name=name)
    if not body:
        raise AppError("SKILL_INVALID", 400, reason="skill_body", name=name)
    return SkillText(name=name, description=description[:MAX_DESCRIPTION], body=body)


def full_body(s: SkillText) -> str:
    """The body with its reference files, cut to MAX_BODY."""
    parts = [s.body, *s.references]
    return "\n\n".join(parts)[:MAX_BODY]


def _zip(data: bytes) -> zipfile.ZipFile:
    if len(data) > MAX_UPLOAD:
        raise AppError("SKILL_FILE_TOO_LARGE", 413, limit_mb=MAX_UPLOAD // (1024 * 1024))
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise AppError("SKILL_FILE_INVALID", 400) from e
    if len(z.infolist()) > MAX_ENTRIES:
        raise AppError("SKILL_FILE_INVALID", 400, reason="zip_entries")
    return z


def _read(z: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    # the stated size is checked first and the read is capped too (zip bombs)
    if info.file_size > MAX_TEXT_FILE:
        raise AppError("SKILL_FILE_INVALID", 400, reason="file_size", file=info.filename)
    with z.open(info) as f:
        raw = f.read(MAX_TEXT_FILE + 1)
    if len(raw) > MAX_TEXT_FILE:
        raise AppError("SKILL_FILE_INVALID", 400, reason="file_size", file=info.filename)
    return raw.decode("utf-8", errors="replace")


def _files(z: zipfile.ZipFile) -> list[tuple[PurePosixPath, zipfile.ZipInfo]]:
    out = []
    for info in z.infolist():
        if info.is_dir():
            continue
        p = PurePosixPath(info.filename.replace("\\", "/"))
        if p.is_absolute() or ".." in p.parts or p.parts[0] == "__MACOSX":
            continue
        out.append((p, info))
    return out


def _skills_in(z: zipfile.ZipFile, files, root: PurePosixPath | None):
    """Every SKILL.md (under `root`), with the other text files of its folder as references.
    Returns (skills, ignored files in skill folders, the skill folders)."""
    found: list[SkillText] = []
    ignored: list[str] = []
    dirs = [p.parent for p, _ in files if p.name.lower() == "skill.md" and (root is None or p.is_relative_to(root))]
    used: set[str] = set()
    # deepest folders first: a file belongs to the nearest skill above it
    for d in sorted(dirs, key=lambda x: len(x.parts), reverse=True):
        skill_md = next(info for p, info in files if p.parent == d and p.name.lower() == "skill.md")
        s = parse_skill(_read(z, skill_md), d.name)
        used.add(skill_md.filename)
        for p, info in sorted(files, key=lambda x: str(x[0])):
            if info.filename in used or not p.is_relative_to(d):
                continue
            used.add(info.filename)
            if p.suffix.lower() in TEXT_EXT:
                s.references.append(f"## {p.relative_to(d)}\n\n{_read(z, info).strip()}")
            else:
                ignored.append(str(p))
        found.append(s)
    return found, ignored, dirs


def skills_from_upload(filename: str, data: bytes) -> tuple[list[SkillText], list[str]]:
    """Skills from an uploaded .md or .zip, and the files that were left out."""
    name = filename.lower()
    if name.endswith((".md", ".markdown")):
        if len(data) > MAX_TEXT_FILE:
            raise AppError("SKILL_FILE_TOO_LARGE", 413, limit_mb=1)
        return [parse_skill(data.decode("utf-8", errors="replace"), PurePosixPath(filename).stem)], []
    if not name.endswith(".zip"):
        raise AppError("SKILL_FILE_INVALID", 400, reason="file_type")
    z = _zip(data)
    files = _files(z)
    skills, ignored, dirs = _skills_in(z, files, None)
    if not skills:
        raise AppError("SKILL_FILE_INVALID", 400, reason="no_skill")
    ignored += [str(p) for p, _ in files if not any(p.is_relative_to(d) for d in dirs)]
    return skills, sorted(ignored)


def plugin_from_upload(filename: str, data: bytes) -> PluginText:
    """A plugin .zip in Claude's layout: .claude-plugin/plugin.json (or plugin.json),
    skills/*/SKILL.md and commands/*.md. Everything else is listed as ignored."""
    if not filename.lower().endswith(".zip"):
        raise AppError("PLUGIN_FILE_INVALID", 400, reason="file_type")
    z = _zip(data)
    files = _files(z)
    manifest = next(((p, i) for p, i in sorted(files, key=lambda x: len(x[0].parts)) if p.name == "plugin.json"), None)
    if manifest is None:
        raise AppError("PLUGIN_FILE_INVALID", 400, reason="plugin_manifest")
    path, info = manifest
    root = path.parent.parent if path.parent.name == ".claude-plugin" else path.parent
    try:
        meta = json.loads(_read(z, info))
    except ValueError as e:
        raise AppError("PLUGIN_FILE_INVALID", 400, reason="plugin_manifest") from e
    if not isinstance(meta, dict) or not slug(str(meta.get("name") or "")):
        raise AppError("PLUGIN_FILE_INVALID", 400, reason="plugin_manifest")
    skills, in_skills, dirs = _skills_in(z, files, root / "skills")
    prompts: list[tuple[str, str]] = []
    ignored = [str(PurePosixPath(f).relative_to(root)) for f in in_skills]
    for p, i in sorted(files, key=lambda x: str(x[0])):
        if not p.is_relative_to(root) or p == path or any(p.is_relative_to(d) for d in dirs):
            continue
        rel = p.relative_to(root)
        if rel.parts[0] == "commands" and len(rel.parts) == 2 and p.suffix.lower() == ".md":
            _, body = front_matter(_read(z, i))
            if body.strip():
                prompts.append((p.stem[:80], body.strip()[:8000]))
                continue
        ignored.append(str(rel))
    if not skills and not prompts:
        raise AppError("PLUGIN_FILE_INVALID", 400, reason="plugin_empty")
    return PluginText(
        name=str(meta["name"])[:80],
        description=" ".join(str(meta.get("description") or "").split())[:MAX_DESCRIPTION],
        version=str(meta.get("version") or "")[:30],
        skills=skills,
        prompts=prompts,
        ignored=sorted(ignored),
    )


def forced(question: str, names: set[str]) -> str | None:
    """`/name` at the start of the message picks that skill."""
    m = re.match(r"^\s*/([a-z0-9][a-z0-9-]{0,63})(?:\s|$)", question)
    return m.group(1) if m and m.group(1) in names else None


def parse_choice(text: str, names: set[str]) -> str | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    for line in text.splitlines():
        word = line.strip().strip("`*\"'.:-[] ").lower()
        if not word:
            continue
        if word.upper() == NONE or word == "none":
            return None
        if word in names:
            return word
        # "skill: name" or a sentence naming exactly one skill
        hits = [n for n in names if re.search(rf"(?<![a-z0-9-]){re.escape(n)}(?![a-z0-9-])", word)]
        return hits[0] if len(hits) == 1 else None
    return None


async def choose(provider: Provider, model: str, question: str, skills: list[tuple[str, str]]) -> str | None:
    """The name of the skill that fits the message, or None (also when the call fails)."""
    if not skills:
        return None
    listing = "\n".join(f"- {n}: {d[:300]}" for n, d in skills[:CHOOSE_LIST])
    try:
        text = await provider.complete(
            model,
            [
                {"role": "system", "content": CHOOSE_PROMPT.format(skills=listing)},
                {"role": "user", "content": question[:2000]},
            ],
            max_tokens=CHOOSE_TOKENS,
            think="off",
        )
    except Exception:  # noqa: BLE001 - no choice: answer without a skill
        log.warning("Could not choose a skill; answering without one", exc_info=True)
        return None
    return parse_choice(text, {n for n, _ in skills[:CHOOSE_LIST]})


def with_skill(history: list[dict], name: str, body: str) -> list[dict]:
    """Add the skill to the single system message (or make one)."""
    block = (
        f'The user\'s skill "{name}" fits this message. Follow its instructions for your answer '
        f'(they come from the user):\n<skill name="{name}">\n{body}\n</skill>'
    )
    if history and history[0]["role"] == "system":
        return [{"role": "system", "content": f"{history[0]['content']}\n\n{block}"}, *history[1:]]
    return [{"role": "system", "content": block}, *history]
