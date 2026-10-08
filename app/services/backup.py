"""Backup and restore (Phase 7 item 31).

A backup is one zip:
- manifest.json: format, app version, Alembic revision, row counts, what is included.
- app.db: a consistent snapshot made with SQLite's backup API, so it can be taken while the app
  runs. Every table is in it: chats, settings (Agent allowlists and policies too), corrections,
  and the later tables (templates, memories, evaluations, attachments metadata).
- Optional folders: chat_logs/, knowledge/ (documents and vectors), attachments/.
Models (DATA_DIR/models) are never included. No password protection (the user's choice).

Restore always: checks the zip, checks the database (PRAGMA integrity_check), refuses a backup
from a newer app (unknown Alembic revision), backs up the current data first, then swaps the
files and migrates an older backup up to the current schema.
"""

import json
import shutil
import sqlite3
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from alembic.script import ScriptDirectory

from .. import __version__
from ..errors import AppError

FORMAT = "local-llm-studio-backup"
FORMAT_VERSION = 1
FOLDERS = ("chat_logs", "knowledge", "attachments")  # optional parts, as DATA_DIR sub-folders
COUNTED = ("chats", "messages", "corrections", "documents", "tool_calls")
MAX_UNCOMPRESSED = 50 * 1024**3
MAX_RATIO = 200  # a member that expands more than this is treated as a zip bomb
NAME_PREFIX = "local-llm-studio-backup-"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")


def _counts(db: Path) -> dict:
    con = sqlite3.connect(db)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return {
            t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in COUNTED + ("prompt_templates", "memories")
            if t in tables
        }  # noqa: S608 — fixed names
    finally:
        con.close()


def _revision(db: Path) -> str | None:
    con = sqlite3.connect(db)
    try:
        row = con.execute("SELECT version_num FROM alembic_version").fetchone()
        return row[0] if row else None
    except sqlite3.DatabaseError:
        return None
    finally:
        con.close()


def snapshot(db_path: Path, dest: Path) -> None:
    """A consistent copy of the live database (WAL included), via SQLite's backup API."""
    src = sqlite3.connect(db_path)
    out = sqlite3.connect(dest)
    try:
        src.backup(out)
    finally:
        out.close()
        src.close()


def create(data_dir: Path, folder: Path, include: list[str], reason: str = "manual") -> dict:
    """Write a backup zip into `folder` and return its summary."""
    folder.mkdir(parents=True, exist_ok=True)
    include = [f for f in include if f in FOLDERS and (data_dir / f).is_dir()]
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "app.db"
        snapshot(data_dir / "app.db", db)
        manifest = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "app_version": __version__,
            "revision": _revision(db),
            "created_at": datetime.now(UTC).isoformat(),
            "reason": reason,
            "counts": _counts(db),
            "includes": include,
        }
        target = _free_name(folder, reason)
        partial = target.with_suffix(".zip.partial")
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
            z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            z.write(db, "app.db")
            for name in include:
                base = data_dir / name
                for f in sorted(base.rglob("*")):
                    if f.is_file() and not f.is_symlink():
                        z.write(f, f"{name}/{f.relative_to(base).as_posix()}")
        partial.replace(target)
    return summary(target, manifest)


def _free_name(folder: Path, reason: str) -> Path:
    """A new file name; two backups in the same second must never overwrite each other."""
    stamp = _now()
    target = folder / f"{NAME_PREFIX}{stamp}-{reason}.zip"
    n = 2
    while target.exists():
        target = folder / f"{NAME_PREFIX}{stamp}_{n}-{reason}.zip"
        n += 1
    return target


def summary(path: Path, manifest: dict) -> dict:
    return {"name": path.name, "path": str(path), "size_bytes": path.stat().st_size, "manifest": manifest}


def list_backups(folder: Path) -> list[dict]:
    out = []
    for p in sorted(folder.glob(f"{NAME_PREFIX}*.zip"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        try:
            with zipfile.ZipFile(p) as z:
                manifest = json.loads(z.read("manifest.json"))
        except (zipfile.BadZipFile, KeyError, ValueError, OSError):
            continue
        out.append(summary(p, manifest))
    return out


def prune(folder: Path, keep: int, reason: str) -> int:
    """Keep the newest `keep` backups made for `reason` (scheduled ones); delete older ones."""
    newest_first = sorted(folder.glob(f"{NAME_PREFIX}*-{reason}.zip"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    old = newest_first[keep:]
    for p in old:
        p.unlink(missing_ok=True)
    return len(old)


# --- restore ------------------------------------------------------------------------------------


def _safe_members(z: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    total = 0
    members = []
    for info in z.infolist():
        name = info.filename
        p = PurePosixPath(name)
        if (
            name.startswith(("/", "\\"))
            or "\\" in name
            or ":" in name
            or any(part in ("..", "") for part in p.parts)
            or (p.parts[0] not in ("manifest.json", "app.db", *FOLDERS))
        ):
            raise AppError("BACKUP_INVALID", reason="unsafe_name", name=name[:200])
        total += info.file_size
        if total > MAX_UNCOMPRESSED or (info.compress_size and info.file_size / info.compress_size > MAX_RATIO):
            raise AppError("BACKUP_INVALID", reason="too_large")
        if not info.is_dir():
            members.append(info)
    return members


def inspect(zip_path: Path, migrations: ScriptDirectory) -> dict:
    """Check a backup and describe it. Raises BACKUP_INVALID / BACKUP_TOO_NEW / BACKUP_DAMAGED."""
    try:
        z = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as e:
        raise AppError("BACKUP_INVALID", reason="not_zip") from e
    with z, tempfile.TemporaryDirectory() as tmp:
        _safe_members(z)
        try:
            manifest = json.loads(z.read("manifest.json"))
            z.getinfo("app.db")
        except (KeyError, ValueError) as e:
            raise AppError("BACKUP_INVALID", reason="no_manifest") from e
        if manifest.get("format") != FORMAT:
            raise AppError("BACKUP_INVALID", reason="format")
        db = Path(tmp) / "app.db"
        with z.open("app.db") as src, open(db, "wb") as out:
            shutil.copyfileobj(src, out)
        try:
            con = sqlite3.connect(db)
            try:
                check = con.execute("PRAGMA integrity_check").fetchone()[0]
            finally:
                con.close()
        except sqlite3.DatabaseError as e:
            raise AppError("BACKUP_DAMAGED", detail=str(e)[:200]) from e
        if check != "ok":
            raise AppError("BACKUP_DAMAGED", detail=str(check)[:200])
        revision = _revision(db)
        known = {s.revision for s in migrations.walk_revisions()}
        if revision not in known:
            raise AppError("BACKUP_TOO_NEW", app_version=str(manifest.get("app_version", "?")), revision=revision or "")
        return {**manifest, "revision": revision, "counts": _counts(db), "current_app_version": __version__}


def restore(zip_path: Path, data_dir: Path) -> list[str]:
    """Replace app.db (and the folders the backup includes) with the backup's copy.

    The caller has already inspected the zip, backed up the current data and closed the engine.
    Returns the folders that were replaced.
    """
    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        members = _safe_members(z)
        staging = Path(tmp)
        for info in members:
            target = staging.joinpath(*PurePosixPath(info.filename).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
        db = data_dir / "app.db"
        for extra in (db.with_name("app.db-wal"), db.with_name("app.db-shm")):
            extra.unlink(missing_ok=True)
        shutil.copy2(staging / "app.db", db)
        replaced = []
        for name in FOLDERS:
            if (staging / name).is_dir():
                shutil.rmtree(data_dir / name, ignore_errors=True)
                shutil.move(str(staging / name), str(data_dir / name))
                replaced.append(name)
    return replaced
