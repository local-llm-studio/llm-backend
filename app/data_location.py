"""Where DATA_DIR is, and moving it to another drive.

Order: the DATA_DIR environment variable (or .env) wins; otherwise the folder chosen in Settings,
kept in a small pointer file in the default location (%APPDATA%\\LocalLLMStudio\\data-location.json);
otherwise the default folder.

Moving is done at the next start, before the database is opened: copying a SQLite database while
it is in use is not safe. The old folder is left in place; the user can delete it after checking.
"""

import json
import logging
import os
import shutil
import uuid
from pathlib import Path

import psutil

from .errors import AppError

log = logging.getLogger(__name__)

POINTER_NAME = "data-location.json"
# Files that belong to a running instance and must not be copied.
SKIP = {"app.lock", "runtime.json", "tmp", POINTER_NAME}
HEADROOM = 1024**3


def default_data_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) if appdata else Path.home() / ".local" / "share"
    return base / "LocalLLMStudio"


def pointer_file() -> Path:
    return default_data_dir() / POINTER_NAME


def read_pointer(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_pointer(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def resolve(pointer: Path | None = None) -> tuple[Path, str]:
    """(data dir, source) where source is "env", "settings" or "default"."""
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"]), "env"
    chosen = read_pointer(pointer or pointer_file()).get("data_dir")
    if chosen:
        return Path(chosen), "settings"
    return default_data_dir(), "default"


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def apply_pending_move(pointer: Path, target: Path) -> str | None:
    """Copy the old data folder into `target` if a move was requested. Returns the old path."""
    data = read_pointer(pointer)
    source = data.get("move_from")
    if not source or Path(data.get("data_dir", "")) != target:
        return None
    src = Path(source)
    if src.exists() and not (target / "app.db").exists():
        target.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            if item.name in SKIP:
                continue
            dest = target / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)
        log.info("Moved app data from %s to %s (the old folder was kept)", src, target)
    data.pop("move_from", None)
    data["moved_from"] = source
    write_pointer(pointer, data)
    return source


def drives() -> list[dict]:
    """Fixed drives with their free space, most free first."""
    out = []
    for part in psutil.disk_partitions(all=False):
        if "cdrom" in part.opts or not part.fstype:
            continue
        try:
            usage = shutil.disk_usage(part.mountpoint)
        except OSError:
            continue
        out.append({"drive": part.mountpoint, "total_bytes": usage.total, "free_bytes": usage.free})
    return sorted(out, key=lambda d: d["free_bytes"], reverse=True)


def choose(pointer: Path, current: Path, source: str, new_path: str, move: bool) -> dict:
    """Validate the new folder and record it; it takes effect at the next start."""
    if source == "env":
        raise AppError("DATA_DIR_FROM_ENV")
    target = Path(new_path.strip())
    if not target.is_absolute() or not target.anchor:
        raise AppError("DATA_DIR_INVALID", path=new_path)
    try:
        target = target.resolve()
    except OSError as e:
        raise AppError("DATA_DIR_INVALID", path=new_path) from e
    cur = current.resolve()
    if target == cur:
        raise AppError("DATA_DIR_SAME")
    if target.is_relative_to(cur) or cur.is_relative_to(target):
        raise AppError("DATA_DIR_NESTED", path=str(target))
    if not Path(target.anchor).exists():
        raise AppError("DATA_DIR_INVALID", path=new_path)
    try:
        target.mkdir(parents=True, exist_ok=True)
        probe = target / f".write-test-{uuid.uuid4().hex}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as e:
        raise AppError("DATA_DIR_NOT_WRITABLE", path=str(target)) from e

    has_data = (target / "app.db").exists()
    if move and not has_data:
        needed = dir_size(cur)
        free = shutil.disk_usage(target).free
        if free < needed + HEADROOM:
            raise AppError("DISK_SPACE_LOW", 507, needed=needed, free=free, path=str(target))
    data = {"data_dir": str(target)}
    if move and not has_data:
        data["move_from"] = str(cur)
    write_pointer(pointer, data)
    return {"pending": str(target), "move": bool(move and not has_data), "uses_existing_data": has_data}
