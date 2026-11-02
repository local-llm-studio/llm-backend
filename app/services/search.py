"""Full-text search over chat titles and messages (SQLite FTS5, trigram tokenizer).

Thai and Lao have no spaces between words, so the trigram tokenizer matches any substring of
3+ characters. Shorter queries fall back to LIKE. The user's text is always passed as a bound
parameter and, for FTS, quoted as one phrase so FTS operators in it have no effect.

Snippets mark matches with \x02 ... \x03 so the frontend can highlight them without HTML.
"""

from sqlalchemy import text
from sqlmodel import Session

MARK_START, MARK_END = "\x02", "\x03"
SNIPPET_CONTEXT = 40  # characters around a LIKE match
LIMIT = 50


def _phrase(q: str) -> str:
    return '"' + q.replace('"', '""') + '"'


def _like(q: str) -> str:
    return "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def _mark(content: str, q: str) -> str:
    i = content.lower().find(q.lower())
    if i < 0:
        return content[: SNIPPET_CONTEXT * 2]
    start, end = max(0, i - SNIPPET_CONTEXT), min(len(content), i + len(q) + SNIPPET_CONTEXT)
    hit = content[i : i + len(q)]
    return (
        ("…" if start else "")
        + content[start:i]
        + MARK_START
        + hit
        + MARK_END
        + content[i + len(q) : end]
        + ("…" if end < len(content) else "")
    )


def search(session: Session, q: str, limit: int = LIMIT) -> list[dict]:
    q = " ".join(q.split())
    if not q:
        return []
    if len(q) >= 3:
        titles = session.exec(
            text(
                "SELECT c.id, c.title, c.updated_at FROM chats_fts f JOIN chats c ON c.id = f.chat_id "
                "WHERE chats_fts MATCH :q AND c.kind = 'chat' AND c.temporary = 0 ORDER BY rank LIMIT :limit"
            ).bindparams(q=_phrase(q), limit=limit)
        ).all()
        messages = session.exec(
            text(
                "SELECT c.id, c.title, c.updated_at, m.id, m.role, "
                "snippet(messages_fts, 0, :ms, :me, '…', 16) "
                "FROM messages_fts f JOIN messages m ON m.id = f.message_id JOIN chats c ON c.id = m.chat_id "
                "WHERE messages_fts MATCH :q AND c.kind = 'chat' AND c.temporary = 0 ORDER BY rank LIMIT :limit"
            ).bindparams(q=_phrase(q), ms=MARK_START, me=MARK_END, limit=limit)
        ).all()
    else:
        like = _like(q)
        titles = session.exec(
            text(
                "SELECT id, title, updated_at FROM chats WHERE kind = 'chat' AND temporary = 0 "
                "AND title LIKE :like ESCAPE '\\' "
                "ORDER BY updated_at DESC LIMIT :limit"
            ).bindparams(like=like, limit=limit)
        ).all()
        rows = session.exec(
            text(
                "SELECT c.id, c.title, c.updated_at, m.id, m.role, m.content FROM messages m "
                "JOIN chats c ON c.id = m.chat_id WHERE m.content LIKE :like ESCAPE '\\' "
                "AND m.role IN ('user','assistant') AND m.status != 'streaming' "
                "AND c.kind = 'chat' AND c.temporary = 0 "
                "ORDER BY m.created_at DESC LIMIT :limit"
            ).bindparams(like=like, limit=limit)
        ).all()
        messages = [(*r[:5], _mark(r[5], q)) for r in rows]

    results = [
        {"chat_id": cid, "title": title, "updated_at": str(updated), "message_id": None, "role": None, "snippet": None}
        for cid, title, updated in titles
    ]
    results += [
        {"chat_id": cid, "title": title, "updated_at": str(updated), "message_id": mid, "role": role, "snippet": snip}
        for cid, title, updated, mid, role, snip in messages
    ]
    # a project's chat opens in its project: say which one
    ids = list({r["chat_id"] for r in results})
    if ids:
        marks = ", ".join(f":c{i}" for i in range(len(ids)))
        rows = session.exec(
            text(f"SELECT id, folder_id FROM chats WHERE id IN ({marks})").bindparams(
                **{f"c{i}": cid for i, cid in enumerate(ids)}
            )
        ).all()
        folder = dict(rows)
        for r in results:
            r["project_id"] = folder.get(r["chat_id"])
    return results[:limit]


def search_notes(session: Session, q: str, limit: int = LIMIT) -> list[dict]:
    """Projects' notes whose title or text holds the words (newest first), with a marked snippet."""
    q = " ".join(q.split())
    if not q:
        return []
    rows = session.exec(
        text(
            "SELECT n.id, n.project_id, n.title, n.body, n.updated_at FROM project_notes n "
            "JOIN chat_folders f ON f.id = n.project_id "
            "WHERE n.title LIKE :like ESCAPE '\\' OR n.body LIKE :like ESCAPE '\\' "
            "ORDER BY n.updated_at DESC LIMIT :limit"
        ).bindparams(like=_like(q), limit=limit)
    ).all()
    return [
        {"note_id": nid, "project_id": pid, "title": title, "updated_at": str(updated), "snippet": _mark(body, q)}
        for nid, pid, title, body, updated in rows
    ]
