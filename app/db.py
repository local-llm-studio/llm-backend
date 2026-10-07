"""Database engine, startup migrations (with a backup first) and crash recovery."""

import logging
import shutil
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, event, text
from sqlmodel import Session, create_engine

from .config import BACKEND_DIR

log = logging.getLogger(__name__)

_engine: Engine | None = None


def make_engine(db_path: Path) -> Engine:
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()

    return engine


def init_engine(db_path: Path) -> Engine:
    global _engine
    _engine = make_engine(db_path)
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        raise RuntimeError("Database engine is not initialised")
    return _engine


def get_session() -> Iterator[Session]:
    with Session(get_engine()) as session:
        yield session


def alembic_config(db_path: Path) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    return cfg


def migrate(db_path: Path, backups_dir: Path) -> str | None:
    """Upgrade to head. If the database exists and is behind, copy it to backups/ first.

    Returns the backup path, or None when no backup was needed.
    """
    cfg = alembic_config(db_path)
    head = ScriptDirectory.from_config(cfg).get_current_head()
    backup = None
    if db_path.exists():
        engine = make_engine(db_path)
        with engine.connect() as conn:
            current = MigrationContext.configure(conn).get_current_revision()
        engine.dispose()
        if current != head:
            backups_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = backups_dir / f"app-{current or 'none'}-{stamp}.db"
            shutil.copy2(db_path, backup)
            log.info("Database backed up to %s before migrating %s -> %s", backup, current, head)
    command.upgrade(cfg, "head")
    return str(backup) if backup else None


def recover_interrupted(engine: Engine) -> int:
    """Replies still marked 'streaming' after a restart were cut off; mark them 'interrupted'."""
    with engine.begin() as conn:
        result = conn.execute(text("UPDATE messages SET status='interrupted' WHERE status='streaming'"))
        # Agent calls cut off by the restart: their approvals lived in memory and are gone.
        conn.execute(
            text(
                'UPDATE tool_calls SET status=\'cancelled\', error_json=\'{"code": "APP_RESTARTED", "params": {}}\' '
                "WHERE status IN ('pending','approved','running')"
            )
        )
        return result.rowcount or 0
