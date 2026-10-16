"""Keeps DATA_DIR/chat_logs/<date>_<chat id>.json and .md in sync with the database.

Same file names and format as the prototype. SQLite always saves; these files are an extra
copy that the "Save chats to files" setting can switch off. Files are written atomically.
"""

import logging
import os
import re
import tempfile
from pathlib import Path

from sqlalchemy import Engine
from sqlmodel import Session

from ..models import Chat
from . import exporting

log = logging.getLogger(__name__)


def _safe_id(chat_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", chat_id)[:40]


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def remove(logs_dir: Path, chat_id: str) -> None:
    cid = _safe_id(chat_id)
    if not cid:
        return
    for f in logs_dir.glob(f"*_{cid}.*"):
        f.unlink(missing_ok=True)


def write(logs_dir: Path, session: Session, chat: Chat) -> None:
    flat = exporting.flat_chat(session, chat)
    remove(logs_dir, chat.id)
    if not flat["msgs"]:
        return  # like the prototype: empty chats are not written
    logs_dir.mkdir(parents=True, exist_ok=True)
    base = logs_dir / f"{flat['created'][:10] or 'undated'}_{_safe_id(chat.id)}"
    _write_atomic(base.with_suffix(".json"), exporting.dumps(flat))
    _write_atomic(base.with_suffix(".md"), exporting.flat_to_markdown(flat))


def enabled(session: Session) -> bool:
    from ..routers.settings import read_all

    return bool(read_all(session)["storage.save_to_files"])


def sync(engine: Engine, logs_dir: Path, chat_id: str) -> None:
    """Write (or remove) the files for one chat. Never raises: the database already has the data."""
    try:
        with Session(engine) as s:
            if not enabled(s):
                return
            chat = s.get(Chat, chat_id)
            if chat is None or chat.kind != "chat" or chat.temporary:  # Compare runs and temporary chats: no files
                remove(logs_dir, chat_id)
            else:
                write(logs_dir, s, chat)
    except Exception:
        log.exception("Could not update chat_logs for %s", chat_id)


def sync_all(engine: Engine, logs_dir: Path) -> None:
    from sqlmodel import select

    with Session(engine) as s:
        ids = list(s.exec(select(Chat.id)))
    for cid in ids:
        sync(engine, logs_dir, cid)
