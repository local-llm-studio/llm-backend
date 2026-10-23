"""Knowledge page: upload documents, index them, search them. Needs the `rag` extra."""

import json
from pathlib import Path, PurePath

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlmodel import col, select

from ..errors import AppError
from ..models import ChatFolder, Chunk, Document, new_id
from ..rag import deps, parse
from ..rag.indexer import embed_settings
from .deps import SessionDep
from .settings import read_all

router = APIRouter()


class SearchBody(BaseModel):
    q: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)


def _files_dir(request: Request) -> Path:
    return request.app.state.cfg.data_dir / "knowledge" / "files"


def _doc_dict(d: Document, progress: tuple[int, int] | None, model: str) -> dict:
    return {
        "id": d.id,
        "name": d.name,
        "status": d.status,
        "error": json.loads(d.error_json) if d.error_json else None,
        "size_bytes": d.size_bytes,
        "mime": d.mime,
        "chunk_count": d.chunk_count,
        "embed_model": d.embed_model,
        # Indexed with another embedding model: not searched until re-indexed.
        "stale": d.status == "ready" and d.embed_model != model,
        "progress": {"done": progress[0], "total": progress[1]} if progress else None,
        "created_at": d.created_at.isoformat(),
    }


def _get(session, document_id: str) -> Document:
    doc = session.get(Document, document_id)
    if doc is None:
        raise AppError("DOCUMENT_NOT_FOUND", 404, document_id=document_id)
    return doc


@router.get("/api/knowledge/status")
def status(session: SessionDep) -> dict:
    provider, model = embed_settings(session)
    missing = deps.missing()
    docs = list(session.exec(select(Document).where(col(Document.project_id).is_(None))))
    return {
        "installed": missing is None,
        "missing_module": missing,
        "install_command": deps.INSTALL_COMMAND,
        "embed_provider": provider,
        "embed_model": model,
        "top_k": read_all(session)["rag.top_k"],
        "documents": len(docs),
        "stale": sum(1 for d in docs if d.status == "ready" and d.embed_model != model),
    }


@router.get("/api/knowledge/documents")
def list_documents(request: Request, session: SessionDep, project: str | None = None) -> list[dict]:
    """The Documents page's documents; with `project`, that project's own documents too."""
    _, model = embed_settings(session)
    progress = request.app.state.indexer.progress
    mine = col(Document.project_id).is_(None)
    q = select(Document).where(mine | (Document.project_id == project) if project else mine)
    docs = session.exec(q.order_by(col(Document.created_at).desc()))
    return [_doc_dict(d, progress.get(d.id), model) for d in docs]


@router.post("/api/knowledge/documents")
async def upload(request: Request, session: SessionDep, filename: str, project: str | None = None) -> dict:
    """The file is the raw request body; indexing starts right away. `project`: the document is
    that project's own (added through its folder), not one of the Documents page."""
    deps.require()
    if project is not None and session.get(ChatFolder, project) is None:
        raise AppError("FOLDER_NOT_FOUND", 404, folder_id=project)
    name = PurePath(filename.replace("\\", "/")).name.strip()[:200]  # never a path from the client
    ext = parse.file_type(name)
    data = await request.body()
    if len(data) > parse.MAX_UPLOAD_BYTES:
        raise AppError("FILE_TOO_LARGE", limit=parse.MAX_UPLOAD_BYTES)
    if not data:
        raise AppError("DOCUMENT_EMPTY")
    _, model = embed_settings(session)
    if not model:
        raise AppError("EMBED_MODEL_NOT_SET")
    doc_id = new_id()
    folder = _files_dir(request)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{doc_id}{ext}"  # our own name: the user's name is only stored as text
    path.write_bytes(data)
    doc = Document(
        id=doc_id, name=name, path=str(path), size_bytes=len(data), mime=parse.TYPES[ext], project_id=project
    )
    session.add(doc)
    session.commit()
    session.refresh(doc)
    request.app.state.indexer.start(doc.id)
    return _doc_dict(doc, (0, 0), model)


@router.delete("/api/knowledge/documents/{document_id}")
def delete_document(document_id: str, request: Request, session: SessionDep) -> dict:
    return remove_document(request, session, _get(session, document_id))


def remove_document(request: Request, session, doc: Document) -> dict:
    """The document, its chunks and vectors, and its stored file."""
    document_id = doc.id
    indexer = request.app.state.indexer
    indexer.cancel(doc.id)
    chunk_ids = list(session.exec(select(Chunk.id).where(Chunk.document_id == doc.id)))
    if deps.missing() is None:
        indexer.store.delete(chunk_ids)
    path = Path(doc.path)
    session.delete(doc)  # chunks go with it (ON DELETE CASCADE)
    session.commit()
    folder = _files_dir(request).resolve()
    if path.resolve().parent == folder:  # only ever delete inside our own files folder
        path.unlink(missing_ok=True)
    return {"deleted": document_id}


@router.post("/api/knowledge/documents/{document_id}/reindex")
async def reindex(document_id: str, request: Request, session: SessionDep) -> dict:
    deps.require()
    doc = _get(session, document_id)
    _, model = embed_settings(session)
    if not model:
        raise AppError("EMBED_MODEL_NOT_SET")
    doc.status, doc.error_json = "indexing", None
    session.add(doc)
    session.commit()
    session.refresh(doc)
    request.app.state.indexer.start(doc.id)
    return _doc_dict(doc, (0, 0), model)


@router.post("/api/knowledge/reindex")
async def reindex_all(request: Request, session: SessionDep) -> dict:
    """After changing the embedding model: index every document again."""
    deps.require()
    _, model = embed_settings(session)
    if not model:
        raise AppError("EMBED_MODEL_NOT_SET")
    docs = list(session.exec(select(Document)))
    for doc in docs:
        doc.status, doc.error_json = "indexing", None
        session.add(doc)
    session.commit()
    for doc in docs:
        request.app.state.indexer.start(doc.id)
    return {"started": len(docs)}


@router.post("/api/knowledge/search")
async def search(body: SearchBody, request: Request, session: SessionDep) -> list[dict]:
    deps.require()
    k = body.k or read_all(session)["rag.top_k"]
    return await request.app.state.indexer.search(session, body.q, k)
