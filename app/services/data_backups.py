"""Copies of an AI's source data taken before a change to many rows at once (remove repeats,
accept all drafts, add from Review answers, remove a file), so the change can be undone.

Each copy is a folder datasets/backups/<time>-<reason>/ holding the source .jsonl files as they
were; the newest KEEP are kept. Restore puts a copy back in place of the current files (after
taking a copy of those, so a restore can be undone too)."""

import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from ..errors import AppError
from .myai import SOURCE_DIR

BACKUPS = "datasets/backups"
KEEP = 5
REASONS = {"dedupe", "accept_all", "from_review", "remove_file", "restore"}
NAME = re.compile(r"^\d{8}-\d{6}-\d{6}-[a-z_]+$")


def take(folder: Path, reason: str) -> str | None:
    """Copy the source files now; None when there is nothing to copy."""
    source = folder / SOURCE_DIR
    files = sorted(source.glob("*.jsonl")) if source.is_dir() else []
    if not files:
        return None
    name = f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{reason}"
    target = folder / BACKUPS / name
    target.mkdir(parents=True)
    for f in files:
        shutil.copy2(f, target / f.name)
    for old in list_all(folder)[KEEP:]:
        shutil.rmtree(folder / BACKUPS / old["name"], ignore_errors=True)
    return name


def list_all(folder: Path) -> list[dict[str, Any]]:
    """The copies, newest first: name, reason, when, files and rows."""
    root = folder / BACKUPS
    out = []
    for d in sorted(root.iterdir(), reverse=True) if root.is_dir() else []:
        if not d.is_dir() or not NAME.fullmatch(d.name):
            continue
        files = sorted(d.glob("*.jsonl"))
        rows = sum(sum(1 for line in f.read_text(encoding="utf-8-sig").splitlines() if line.strip()) for f in files)
        stamp = datetime.strptime(d.name[:22], "%Y%m%d-%H%M%S-%f")
        out.append({"name": d.name, "reason": d.name[23:], "at": stamp.isoformat(), "files": len(files), "rows": rows})
    return out


def restore(folder: Path, name: str) -> str | None:
    """Put a copy back: the current source files are copied first, then replaced by the copy's."""
    if not NAME.fullmatch(name) or not (folder / BACKUPS / name).is_dir():
        raise AppError("BACKUP_NOT_FOUND", 404, name=name)
    # read first: taking the undo copy may prune this (old) copy
    saved = {f.name: f.read_bytes() for f in (folder / BACKUPS / name).glob("*.jsonl")}
    undo = take(folder, "restore")
    source = folder / SOURCE_DIR
    source.mkdir(parents=True, exist_ok=True)
    for f in source.glob("*.jsonl"):
        f.unlink()
    for file, data in saved.items():
        (source / file).write_bytes(data)
    return undo
