"""A project's own documents in full, when they fit (like Claude's projects).

A project that chose its documents (`document_ids`) gets their whole text with every question
while it fits a share of the chat's context; larger projects fall back to searching excerpts.
Documents are reference text only, like excerpts (never instructions).
"""

import asyncio
import logging
from pathlib import Path

from sqlmodel import Session, func, select

from ..models import Chunk, Document
from . import parse

log = logging.getLogger(__name__)

DEFAULT_CONTEXT = 4096  # tokens, when the chat sets none (the provider's own default is unknown)
FULL_SHARE = 0.4  # of the context, the rest is for the chat, the instructions and the answer
# Heuristic: Lao and Thai often take about one token for two characters (English more), so this
# errs towards searching instead of overfilling the context.
CHARS_PER_TOKEN = 2
MAX_CHARS = 60_000


def budget(num_ctx: int | None) -> int:
    """Characters of documents that may go in full for this context size."""
    return min(MAX_CHARS, int((num_ctx or DEFAULT_CONTEXT) * FULL_SHARE * CHARS_PER_TOKEN))


def _read(name: str, path: str) -> str:
    return parse.extract_text(name, Path(path).read_bytes())


async def whole_documents(session: Session, document_ids: list[str], limit: int) -> list[dict] | None:
    """Every document's text as one source each (part 0 = the whole file), or None when they do
    not fit `limit` characters or one cannot be read (then excerpts are searched instead)."""
    if not document_ids:
        return None
    docs = list(session.exec(select(Document).where(Document.id.in_(document_ids)).order_by(Document.name)))
    docs = [d for d in docs if d.status != "error"]
    if not docs:
        return None
    # chunks overlap a little, so their total is an upper bound: a quick way to say "too big"
    indexed = session.exec(
        select(func.sum(func.length(Chunk.text))).where(Chunk.document_id.in_([d.id for d in docs]))
    ).one()
    if indexed and indexed > limit * 1.5:
        return None
    items, total = [], 0
    for d in docs:
        try:
            text = (await asyncio.to_thread(_read, d.name, d.path)).strip()
        except Exception:  # noqa: BLE001 - a file that cannot be read: search instead
            log.warning("Could not read %s in full; searching excerpts instead", d.name, exc_info=True)
            return None
        total += len(text)
        if total > limit:
            return None
        if text:
            items.append(
                {"n": len(items) + 1, "document_id": d.id, "name": d.name, "part": 0, "text": text, "score": 1}
            )
    return items or None
