"""Tools that change files (docs/AGENT_THREAT_MODEL.md §4). Importing this module registers them.

T2: create_file, write_file, copy, move, rename. Inside the allowed folders only; nothing is
ever overwritten except by write_file, whose dialog shows the diff.
T3: delete. One path per call, no wildcards, to the Recycle Bin only (send2trash, the `agent`
extra), never a permanent delete.

Each tool computes its preview again just before acting and refuses if it differs from what
the user approved (the file changed, a link was swapped in, the folder grew).
"""

import asyncio
import difflib
import hashlib
import os
import shutil
import stat

from ..errors import AppError
from . import paths
from .builtin import PATH, _decode, _is_link, _obj, _resolve
from .tools import Tool, ToolContext, register

MAX_WRITE_CHARS = 100_000
MAX_DIFF_CHARS = 20_000
MAX_ITEMS = 10_000  # a folder to copy or delete may hold at most this many entries
MAX_COPY_BYTES = 1024**3
INSTALL_COMMAND = os.environ.get("AGENT_INSTALL_COMMAND", 'pip install -e ".[agent]"')


def has_send2trash() -> bool:
    try:
        import send2trash  # noqa: F401
    except ImportError:
        return False
    return True


def _same_as_approved(ctx: ToolContext, preview: dict) -> None:
    if ctx.approved_preview is not None and preview != ctx.approved_preview:
        raise AppError("CHANGED_SINCE_APPROVAL")


def _parent(real: str) -> str:
    return os.path.dirname(real)


def _check_parent(ctx: ToolContext, real: str) -> None:
    """New items may only go into a folder inside the roots (created there if missing)."""
    parent = _parent(real)
    if not any(paths.is_within(parent, os.path.realpath(r)) for r in ctx.config.roots):
        raise paths.deny(real, "outside_roots")


def _scan(real: str) -> tuple[int, int]:
    """(entries, bytes) under a folder, without following links. Refuses folders holding links
    or junctions: copying them would read outside the allowed folders."""
    items = size = 0
    for current, dirs, files in os.walk(real, followlinks=False):
        for name in dirs + files:
            full = os.path.join(current, name)
            st = os.lstat(full)
            if _is_link(st):
                raise AppError("FOLDER_HAS_LINKS", path=full)
            items += 1
            if stat.S_ISREG(st.st_mode):
                size += st.st_size
            if items > MAX_ITEMS:
                raise AppError("TOO_MANY_ITEMS", path=real, limit=MAX_ITEMS)
    return items, size


def _sha256(real: str) -> str:
    with open(real, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# --- create / write ------------------------------------------------------------------------


def _write_preview(args: dict, ctx: ToolContext, allow_overwrite: bool) -> dict:
    real = _resolve(ctx, args["path"], must_exist=False)
    _check_parent(ctx, real)
    content = args["content"]
    exists = os.path.lexists(real)
    if exists and not allow_overwrite:
        raise AppError("FILE_EXISTS", path=real)
    if exists and not os.path.isfile(real):
        raise AppError("NOT_A_FILE", path=real)
    preview: dict = {"path": real, "folder": _parent(real), "overwrite": exists}
    if exists:
        with open(real, "rb") as f:
            data = f.read(1_000_001)
        if len(data) > 1_000_000:
            raise AppError("FILE_TOO_LARGE", path=real, limit=1_000_000)
        old = _decode(data, real)  # refuses binary files: they are never overwritten
        lines = difflib.unified_diff(
            old.splitlines(keepends=True), content.splitlines(keepends=True), "before", "after", n=2
        )
        preview["sha256"] = hashlib.sha256(data).hexdigest()
    else:
        lines = (f"+{line}" for line in content.splitlines(keepends=True))
    diff = "".join(lines)
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n[… the rest of the changes is not shown]"
    preview["diff"] = diff or "(no change)"
    preview["size_bytes"] = len(content.encode("utf-8"))
    return preview


def _known(ctx: ToolContext, real: str, content: str) -> None:
    """The model wrote this content, so it knows the file: edit_file may change it next."""
    if ctx.read_hashes is not None:
        ctx.read_hashes[real] = hashlib.sha256(content.encode("utf-8")).hexdigest()


def _write(real: str, content: str) -> None:
    os.makedirs(_parent(real), exist_ok=True)
    tmp = real + ".agent-tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(content)
    os.replace(tmp, real)


def _writer(allow_overwrite: bool):
    def preview(args: dict, ctx: ToolContext) -> dict:
        return _write_preview(args, ctx, allow_overwrite)

    async def run(args: dict, ctx: ToolContext) -> str:
        p = preview(args, ctx)
        _same_as_approved(ctx, p)
        await asyncio.to_thread(_write, p["path"], args["content"])
        _known(ctx, p["path"], args["content"])
        return f"{'Replaced' if p['overwrite'] else 'Created'} {p['path']} ({p['size_bytes']} bytes)."

    return preview, run


CONTENT = {"type": "string", "maxLength": MAX_WRITE_CHARS, "description": "The whole text of the file"}
_p, _r = _writer(False)
register(
    Tool(
        "create_file",
        "T2",
        "Create a new text file inside the user's allowed folders. Fails if the file exists.",
        _obj(path=PATH, content=CONTENT),
        run=_r,
        preview=_p,
    )
)
_p, _r = _writer(True)
register(
    Tool(
        "write_file",
        "T2",
        "Write a text file inside the user's allowed folders, replacing it if it exists "
        "(the user sees the changes before allowing it).",
        _obj(path=PATH, content=CONTENT),
        run=_r,
        preview=_p,
    )
)


# --- edit_file (Phase 10 item 72, T-14) ----------------------------------------------------


def _diff(old: str, new: str) -> str:
    lines = difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True), "before", "after", n=2)
    diff = "".join(lines)
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n[… the rest of the changes is not shown]"
    return diff or "(no change)"


def _edit_plan(args: dict, ctx: ToolContext) -> tuple[dict, str]:
    """(preview, new text). Only a UTF-8 text file the model read in this turn or task and that
    is unchanged since; the old text must be found exactly once unless replace_all."""
    real = _resolve(ctx, args["path"])
    if not os.path.isfile(real):
        raise AppError("NOT_A_FILE", path=real)
    with open(real, "rb") as f:
        data = f.read(1_000_001)
    if len(data) > 1_000_000:
        raise AppError("FILE_TOO_LARGE", path=real, limit=1_000_000)
    sha = hashlib.sha256(data).hexdigest()
    if ctx.read_hashes is None or real not in ctx.read_hashes:
        raise AppError("EDIT_NOT_READ", path=real)
    if ctx.read_hashes[real] != sha:
        raise AppError("EDIT_FILE_CHANGED", path=real)
    if b"\x00" in data[:8192]:
        raise AppError("FILE_NOT_TEXT", path=real)
    try:
        old = data.decode("utf-8-sig")  # written back as UTF-8: other encodings are not edited
    except UnicodeDecodeError as e:
        raise AppError("FILE_NOT_UTF8", path=real) from e
    find, replace = args["old_text"], args["new_text"]
    if not find:
        raise AppError("INVALID_TOOL_ARGS", field="old_text", reason="empty")
    count = old.count(find)
    if count == 0:
        raise AppError("EDIT_NO_MATCH", path=real)
    if count > 1 and not args["replace_all"]:
        raise AppError("EDIT_AMBIGUOUS", path=real, count=count)
    new = old.replace(find, replace) if args["replace_all"] else old.replace(find, replace, 1)
    preview = {
        "path": real,
        "folder": _parent(real),
        "overwrite": True,  # an edit always asks, like an overwrite (the user sees the diff)
        "replacements": count if args["replace_all"] else 1,
        "sha256": sha,
        "diff": _diff(old, new),
        "size_bytes": len(new.encode("utf-8")),
    }
    return preview, new


def _edit_preview(args: dict, ctx: ToolContext) -> dict:
    return _edit_plan(args, ctx)[0]


async def _edit_run(args: dict, ctx: ToolContext) -> str:
    p, new = _edit_plan(args, ctx)
    _same_as_approved(ctx, p)
    await asyncio.to_thread(_write, p["path"], new)
    _known(ctx, p["path"], new)
    return f"Edited {p['path']}: {p['replacements']} replacement(s), now {p['size_bytes']} bytes."


register(
    Tool(
        "edit_file",
        "T2",
        "Change part of a text file inside the user's allowed folders: replace `old_text` with "
        "`new_text`. Read the file with read_text_file first, in this conversation. `old_text` "
        "must be copied exactly from the file and found once (or set replace_all). The user sees "
        "the changes before allowing it.",
        {
            "type": "object",
            "properties": {
                "path": PATH,
                "old_text": {"type": "string", "maxLength": MAX_WRITE_CHARS},
                "new_text": {"type": "string", "maxLength": MAX_WRITE_CHARS},
                "replace_all": {"type": "boolean", "default": False},
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
        run=_edit_run,
        preview=_edit_preview,
    )
)


# --- copy / move / rename -----------------------------------------------------------------


def _pair_preview(ctx: ToolContext, source: str, destination: str, scan: bool) -> dict:
    src = _resolve(ctx, source)
    if any(os.path.normcase(src) == os.path.normcase(os.path.realpath(r)) for r in ctx.config.roots):
        raise paths.deny(src, "is_root")  # an allowed folder itself cannot be moved or renamed
    dst = _resolve(ctx, destination, must_exist=False)
    _check_parent(ctx, dst)
    if os.path.lexists(dst):
        raise AppError("FILE_EXISTS", path=dst)
    if paths.is_within(dst, src):
        raise paths.deny(dst, "into_itself")
    preview: dict = {
        "path": src,
        "destination": dst,
        # Both ends must be inside a folder granted for this chat to skip the dialog.
        "folder": os.path.commonpath([_parent(src), _parent(dst)]),
    }
    if os.path.isdir(src):
        if scan:
            items, size = _scan(src)
            if size > MAX_COPY_BYTES:
                raise AppError("FILE_TOO_LARGE", path=src, limit=MAX_COPY_BYTES)
            preview["items"] = items
            preview["size_bytes"] = size
    else:
        preview["size_bytes"] = os.path.getsize(src)
    return preview


def _copy_preview(args: dict, ctx: ToolContext) -> dict:
    return _pair_preview(ctx, args["source"], args["destination"], scan=True)


async def _copy_run(args: dict, ctx: ToolContext) -> str:
    p = _copy_preview(args, ctx)
    _same_as_approved(ctx, p)

    def go() -> None:
        os.makedirs(_parent(p["destination"]), exist_ok=True)
        if os.path.isdir(p["path"]):
            shutil.copytree(p["path"], p["destination"], symlinks=True)
        else:
            shutil.copy2(p["path"], p["destination"])

    await asyncio.to_thread(go)
    return f"Copied {p['path']} to {p['destination']}."


def _move_preview(args: dict, ctx: ToolContext) -> dict:
    return _pair_preview(ctx, args["source"], args["destination"], scan=False)


def _rename_preview(args: dict, ctx: ToolContext) -> dict:
    name = args["new_name"]
    paths.check_syntax(name)
    if any(c in name for c in "\\/:") or name in (".", ".."):
        raise AppError("INVALID_TOOL_ARGS", field="new_name", reason="name_only")
    src = _resolve(ctx, args["path"])
    return _pair_preview(ctx, src, os.path.join(_parent(src), name), scan=False)


def _mover(preview):
    async def run(args: dict, ctx: ToolContext) -> str:
        p = preview(args, ctx)
        _same_as_approved(ctx, p)

        def go() -> None:
            os.makedirs(_parent(p["destination"]), exist_ok=True)
            shutil.move(p["path"], p["destination"])

        await asyncio.to_thread(go)
        return f"Moved {p['path']} to {p['destination']}."

    return run


PAIR = _obj(source=PATH, destination=PATH)
register(
    Tool(
        "copy",
        "T2",
        "Copy a file or folder to a new path inside the user's allowed folders (never overwrites).",
        PAIR,
        run=_copy_run,
        preview=_copy_preview,
        timeout=120.0,
    )
)
register(
    Tool(
        "move",
        "T2",
        "Move a file or folder to a new path inside the user's allowed folders (never overwrites).",
        PAIR,
        run=_mover(_move_preview),
        preview=_move_preview,
        timeout=120.0,
    )
)
register(
    Tool(
        "rename",
        "T2",
        "Rename a file or folder inside the user's allowed folders; `new_name` is only the new name.",
        _obj(path=PATH, new_name={"type": "string", "maxLength": 255}),
        run=_mover(_rename_preview),
        preview=_rename_preview,
    )
)


# --- delete (T3) ---------------------------------------------------------------------------


def _delete_preview(args: dict, ctx: ToolContext) -> dict:
    if not has_send2trash():
        raise AppError("AGENT_EXTRA_MISSING", command=INSTALL_COMMAND)
    real = _resolve(ctx, args["path"])
    if any(os.path.normcase(real) == os.path.normcase(os.path.realpath(r)) for r in ctx.config.roots):
        raise paths.deny(real, "is_root")
    preview: dict = {"path": real}
    if os.path.isdir(real) and not _is_link(os.lstat(real)):
        items, size = _scan(real)
        preview["items"] = items
        preview["size_bytes"] = size
    else:
        preview["size_bytes"] = os.lstat(real).st_size
        preview["sha256"] = _sha256(real) if os.path.isfile(real) and not _is_link(os.lstat(real)) else None
    return preview


async def _delete_run(args: dict, ctx: ToolContext) -> str:
    p = _delete_preview(args, ctx)
    _same_as_approved(ctx, p)
    from send2trash import send2trash

    await asyncio.to_thread(send2trash, p["path"])
    return f"Moved {p['path']} to the Recycle Bin."


register(
    Tool(
        "delete",
        "T3",
        "Move one file or folder inside the user's allowed folders to the Recycle Bin. "
        "One path per call; no wildcards.",
        _obj(path=PATH),
        run=_delete_run,
        preview=_delete_preview,
        timeout=60.0,
        enabled=lambda cfg: has_send2trash(),
    )
)
