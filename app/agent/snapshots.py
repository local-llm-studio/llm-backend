"""Snapshots and undo for T2 tool calls (Phase 10 item 73; threat model T-11, T-14).

Before a T2 call runs, `before()` captures what it will change: the old bytes of a file that is
created, written or edited; the two paths of a move or rename; the copy's path. After the call
succeeded, `save()` stores that (old bytes under DATA_DIR/agent/snapshots, which no tool can
reach) with the SHA-256 of the result. `undo()` is a user action only (no tool): it puts things
back, refusing when the result changed since or a path is no longer in an allowed folder.
"""

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Engine
from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import AgentSnapshot, new_id, now
from . import paths

MAX_TOTAL_BYTES = 500_000_000  # stored old contents; the oldest are pruned beyond this
CONTENT_TOOLS = {"create_file", "write_file", "edit_file"}
MOVE_TOOLS = {"move", "rename"}


@dataclass
class Before:
    tool: str
    kind: str  # content | move | copy
    path: str
    other_path: str | None
    existed: bool
    data: bytes | None


def _sha(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def before(tool: str, preview: dict) -> Before | None:
    """What this call will change, read before it runs. A failure refuses the call: no change
    without a way back."""
    try:
        if tool in CONTENT_TOOLS:
            path = preview["path"]
            existed = os.path.isfile(path)
            data = Path(path).read_bytes() if existed else None
            return Before(tool, "content", path, None, existed, data)
        if tool in MOVE_TOOLS:
            return Before(tool, "move", preview["path"], preview["destination"], True, None)
        if tool == "copy":
            return Before(tool, "copy", preview["path"], preview["destination"], False, None)
    except OSError as e:
        raise AppError("SNAPSHOT_FAILED", path=preview.get("path", ""), detail=str(e)[:200]) from e
    return None


def save(engine: Engine, folder: Path, call_id: str, chat_id: str, b: Before) -> None:
    result = b.path if b.kind == "content" else b.other_path
    stored = None
    if b.data is not None:
        folder.mkdir(parents=True, exist_ok=True)
        stored = f"{new_id()}.bin"
        (folder / stored).write_bytes(b.data)
    with Session(engine) as s:
        s.add(
            AgentSnapshot(
                call_id=call_id,
                chat_id=chat_id,
                tool=b.tool,
                kind=b.kind,
                path=b.path,
                other_path=b.other_path,
                existed=b.existed,
                stored=stored,
                bytes=len(b.data or b""),
                after_sha256=_sha(result) if result else None,
            )
        )
        s.commit()
        prune(s, folder)


def prune(session: Session, folder: Path, limit: int | None = None) -> int:
    """Remove the oldest stored contents beyond the limit; returns how many were removed. Their
    rows stay (the change is listed) but can no longer be undone."""
    limit = MAX_TOTAL_BYTES if limit is None else limit
    query = select(AgentSnapshot).where(col(AgentSnapshot.stored).is_not(None))
    rows = list(session.exec(query.order_by(col(AgentSnapshot.created_at))))
    total = sum(r.bytes for r in rows)
    removed = 0
    for r in rows:
        if total <= limit:
            break
        (folder / r.stored).unlink(missing_ok=True)  # type: ignore[operator]
        total -= r.bytes
        r.stored = None
        session.add(r)
        removed += 1
    session.commit()
    return removed


def status_map(session: Session, call_ids: list[str]) -> dict[str, str]:
    """call id -> "available" | "undone" | "unavailable" (old content pruned)."""
    if not call_ids:
        return {}
    out = {}
    for r in session.exec(select(AgentSnapshot).where(col(AgentSnapshot.call_id).in_(call_ids))):
        if r.undone_at:
            out[r.call_id] = "undone"
        elif r.kind == "content" and r.existed and not r.stored:
            out[r.call_id] = "unavailable"
        else:
            out[r.call_id] = "available"
    return out


def undo(session: Session, folder: Path, call_id: str, roots: list[str], protected: list[str]) -> dict:
    row = session.exec(select(AgentSnapshot).where(AgentSnapshot.call_id == call_id)).first()
    if row is None:
        raise AppError("UNDO_NOT_AVAILABLE", 404, call_id=call_id)
    if row.undone_at:
        raise AppError("UNDO_ALREADY_DONE", 409, call_id=call_id)

    def allowed(p: str) -> str:  # still inside an allowed folder, outside protected ones
        return paths.resolve_in_roots(p, roots, protected, must_exist=False)

    def unchanged(p: str) -> None:
        if _sha(p) != row.after_sha256:
            raise AppError("UNDO_FILE_CHANGED", 409, path=p)

    if row.kind == "content":
        real = allowed(row.path)
        unchanged(real)
        if row.existed:
            if not row.stored:
                raise AppError("UNDO_PRUNED", 409, path=real)
            tmp = real + ".agent-tmp"
            Path(tmp).write_bytes((folder / row.stored).read_bytes())
            os.replace(tmp, real)
        else:
            os.remove(real)  # the file this call created
    elif row.kind == "move":
        back, now_at = allowed(row.path), allowed(row.other_path or "")
        if os.path.lexists(back) or not os.path.lexists(now_at):
            raise AppError("UNDO_FILE_CHANGED", 409, path=now_at)
        if os.path.isfile(now_at):
            unchanged(now_at)
        shutil.move(now_at, back)
    else:  # copy: remove the copy
        copy = allowed(row.other_path or "")
        if os.path.isfile(copy):
            unchanged(copy)
            os.remove(copy)
        elif os.path.isdir(copy):
            from .files import has_send2trash

            if not has_send2trash():
                raise AppError("UNDO_UNSUPPORTED", 409, path=copy)
            from send2trash import send2trash

            send2trash(copy)  # a copied folder goes to the Recycle Bin
        else:
            raise AppError("UNDO_FILE_CHANGED", 409, path=copy)
    if row.stored:
        (folder / row.stored).unlink(missing_ok=True)
        row.stored = None
    row.undone_at = now()
    session.add(row)
    session.commit()
    return {"call_id": call_id, "tool": row.tool, "undone": True}
