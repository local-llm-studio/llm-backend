"""Index documents (parse → chunk → embed → store) and find excerpts for a question.

One asyncio job per document. Parsing and the vector store run in threads; embedding calls go to
the local provider chosen in Settings (rag.embed_provider / rag.embed_model). Progress is kept
in memory; a job cut off by a restart is marked as an error at startup (mark_interrupted).
"""

import asyncio
import json
import logging
from pathlib import Path

from sqlalchemy import Engine, text
from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import Chunk, Document
from ..providers import get_provider
from . import parse
from .chunk import split
from .store import VectorStore

log = logging.getLogger(__name__)

BATCH = 16
MAX_CHUNKS = 20_000  # about 20 MB of text per document
# LM Studio answers 500 to embedding requests that arrive together while it loads the model, so
# requests go one at a time, and a failed one is tried again after a pause.
EMBED_RETRIES = 2
EMBED_RETRY_SECONDS = 2.0


def embed_settings(session: Session) -> tuple[str, str]:
    from ..routers.settings import read_all

    s = read_all(session)
    return s["rag.embed_provider"], s["rag.embed_model"]


def mark_interrupted(engine: Engine) -> int:
    """Documents still 'indexing' after a restart lost their job."""
    error = json.dumps({"code": "INDEX_INTERRUPTED", "params": {}})
    with engine.begin() as conn:
        r = conn.execute(
            text("UPDATE documents SET status = 'error', error_json = :e WHERE status = 'indexing'"), {"e": error}
        )
        return r.rowcount or 0


class Indexer:
    def __init__(self, engine_fn, store: VectorStore):
        self._engine = engine_fn  # app.db engine (a function, so tests and restarts get the current one)
        self.store = store
        self.progress: dict[str, tuple[int, int]] = {}  # document id -> (chunks done, chunks total)
        self._tasks: dict[str, asyncio.Task] = {}
        self._embed_lock = asyncio.Lock()

    async def _embed(self, provider, model: str, texts: list[str]) -> list[list[float]]:
        for attempt in range(EMBED_RETRIES + 1):
            try:
                async with self._embed_lock:
                    return await provider.embed(model, texts)
            except AppError as e:
                if e.code != "EMBED_FAILED" or attempt == EMBED_RETRIES:
                    raise
                await asyncio.sleep(EMBED_RETRY_SECONDS)
        raise AssertionError("unreachable")

    def start(self, document_id: str) -> None:
        self.cancel(document_id)
        self.progress[document_id] = (0, 0)
        self._tasks[document_id] = asyncio.create_task(self._run(document_id))

    def cancel(self, document_id: str) -> None:
        task = self._tasks.pop(document_id, None)
        if task:
            task.cancel()
        self.progress.pop(document_id, None)

    def shutdown(self) -> None:
        for task in self._tasks.values():
            task.cancel()

    async def wait(self, document_id: str) -> None:
        """For tests: wait until the document's job has finished."""
        task = self._tasks.get(document_id)
        if task:
            await asyncio.gather(task, return_exceptions=True)

    def _set(self, document_id: str, **fields) -> None:
        with Session(self._engine()) as s:
            doc = s.get(Document, document_id)
            if doc:
                for k, v in fields.items():
                    setattr(doc, k, v)
                s.add(doc)
                s.commit()

    def _replace_chunks(self, document_id: str, pieces: list[str]) -> list[str]:
        """Drop the document's old chunks (rows and vectors) and add the new ones; returns ids."""
        with Session(self._engine()) as s:
            old = list(s.exec(select(Chunk).where(Chunk.document_id == document_id)))
            self.store.delete([c.id for c in old])
            for c in old:
                s.delete(c)
            new = [Chunk(document_id=document_id, ordinal=i, text=t) for i, t in enumerate(pieces)]
            s.add_all(new)
            s.commit()
            return [c.id for c in new]

    async def _run(self, document_id: str) -> None:
        try:
            with Session(self._engine()) as s:
                doc = s.get(Document, document_id)
                if doc is None:
                    return
                name, path = doc.name, Path(doc.path)
                provider_name, model = embed_settings(s)
                if not model:
                    raise AppError("EMBED_MODEL_NOT_SET")
                provider = get_provider(provider_name, s)
            data = await asyncio.to_thread(path.read_bytes)
            content = await asyncio.to_thread(parse.extract_text, name, data)
            pieces = split(content)[:MAX_CHUNKS]
            if not pieces:
                raise AppError("DOCUMENT_EMPTY")
            ids = await asyncio.to_thread(self._replace_chunks, document_id, pieces)
            self.progress[document_id] = (0, len(ids))
            dims = None
            for i in range(0, len(ids), BATCH):
                vectors = await self._embed(provider, model, pieces[i : i + BATCH])
                dims = len(vectors[0])
                await asyncio.to_thread(self.store.add, ids[i : i + BATCH], vectors)
                self.progress[document_id] = (min(i + BATCH, len(ids)), len(ids))
            self._set(
                document_id,
                status="ready",
                error_json=None,
                chunk_count=len(ids),
                embed_provider=provider_name,
                embed_model=model,
                dims=dims,
            )
        except asyncio.CancelledError:
            raise
        except AppError as e:
            self._set(document_id, status="error", error_json=json.dumps({"code": e.code, "params": e.params}))
        except Exception as e:  # never leave a document "indexing"
            log.exception("Indexing failed for %s", document_id)
            error = {"code": "INDEX_FAILED", "params": {"detail": str(e)[:300]}}
            self._set(document_id, status="error", error_json=json.dumps(error))
        finally:
            self._tasks.pop(document_id, None)
            self.progress.pop(document_id, None)

    async def search(self, session: Session, question: str, k: int, documents: list[str] | None = None) -> list[dict]:
        """The k excerpts nearest to the question, from documents indexed with the current model
        (only from `documents` when given: a project's chosen documents)."""
        if documents is not None and not documents:
            return []
        provider_name, model = embed_settings(session)
        if not model:
            raise AppError("EMBED_MODEL_NOT_SET")
        provider = get_provider(provider_name, session)
        vector = (await self._embed(provider, model, [question]))[0]
        # extra, for filtered-out ones (many more when only some documents count)
        hits = await asyncio.to_thread(self.store.search, vector, k * 3 if documents is None else k * 30)
        if not hits:
            return []
        ids = [cid for cid, _ in hits]
        query = (
            select(Chunk, Document)
            .join(Document, Document.id == Chunk.document_id)  # type: ignore[arg-type]
            .where(col(Chunk.id).in_(ids), Document.status == "ready", Document.embed_model == model)
        )
        if documents is not None:
            query = query.where(col(Document.id).in_(documents))
        else:  # all documents: those of the Documents page, not a project's own
            query = query.where(col(Document.project_id).is_(None))
        rows = session.exec(query).all()
        by_id = {c.id: (c, d) for c, d in rows}
        out = []
        for cid, distance in hits:
            if cid in by_id and len(out) < k:
                c, d = by_id[cid]
                out.append(
                    {
                        "n": len(out) + 1,
                        "document_id": d.id,
                        "name": d.name,
                        "part": c.ordinal + 1,
                        "text": c.text,
                        "score": round(1 - distance, 3),
                    }
                )
        return out
