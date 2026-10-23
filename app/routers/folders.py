"""Chat folders (chat list): create, rename, delete. A chat is in at most one folder
(chats.folder_id, set with PATCH /api/chats/{id}). Deleting a folder keeps its chats: they move out
of it."""

import json

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, field_validator
from sqlmodel import col, select, update

from ..agent import config as agent_config
from ..agent import paths as agent_paths
from ..errors import AppError
from ..models import Chat, ChatFolder, Document
from .deps import SessionDep

router = APIRouter()


class FolderBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)

    @field_validator("name")
    @classmethod
    def _trimmed(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("empty")
        return v


class FolderPatch(BaseModel):
    """Rename, or set the project: instructions and the documents its chats search."""

    name: str | None = Field(default=None, min_length=1, max_length=80)
    instructions: str | None = Field(default=None, max_length=4000)
    document_ids: list[str] | None = Field(default=None, max_length=500)
    all_documents: bool | None = None  # True: back to every document
    # Phase 13 (T-20): the project's folder on this PC for Agent mode; "" removes it
    root_path: str | None = Field(default=None, max_length=1000)

    @field_validator("name")
    @classmethod
    def _trimmed(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = " ".join(v.split())
        if not v:
            raise ValueError("empty")
        return v


def check_project_root(request: Request, session, raw: str) -> str:
    """The real path of a project folder, or PATH_DENIED (the same rules as Agent folders)."""
    cfg = agent_config.read(session)
    protected = agent_paths.effective_protected(request.app.state.agent_protected, cfg)
    return agent_paths.check_root(raw.strip(), protected, request.app.state.cfg.data_dir)


def document_ids(f: ChatFolder) -> list[str] | None:
    return json.loads(f.document_ids_json) if f.document_ids_json else None


def folder_dict(f: ChatFolder) -> dict:
    return {
        "id": f.id,
        "name": f.name,
        "created_at": f.created_at.isoformat(),
        "instructions": f.instructions,
        "document_ids": document_ids(f),
        "root_path": f.root_path,
    }


def get_folder(session, folder_id: str) -> ChatFolder:
    folder = session.get(ChatFolder, folder_id)
    if folder is None:
        raise AppError("FOLDER_NOT_FOUND", 404, folder_id=folder_id)
    return folder


@router.get("/api/folders")
def list_folders(session: SessionDep) -> list[dict]:
    return [folder_dict(f) for f in session.exec(select(ChatFolder).order_by(col(ChatFolder.created_at)))]


@router.post("/api/folders")
def create_folder(body: FolderBody, session: SessionDep) -> dict:
    folder = ChatFolder(name=body.name)
    session.add(folder)
    session.commit()
    session.refresh(folder)
    return folder_dict(folder)


@router.patch("/api/folders/{folder_id}")
def update_folder(folder_id: str, body: FolderPatch, request: Request, session: SessionDep) -> dict:
    folder = get_folder(session, folder_id)
    if body.root_path is not None:
        # checked like an allowed folder of the Agent (T-20): local, not a drive root, not protected
        folder.root_path = check_project_root(request, session, body.root_path) if body.root_path.strip() else None
    if body.name is not None:
        folder.name = body.name
    if body.instructions is not None:
        folder.instructions = body.instructions.strip()
    if body.all_documents:
        folder.document_ids_json = None
    elif body.document_ids is not None:
        known = {d.id for d in session.exec(select(Document).where(col(Document.id).in_(body.document_ids)))}
        folder.document_ids_json = json.dumps([i for i in dict.fromkeys(body.document_ids) if i in known])
    session.add(folder)
    session.commit()
    session.refresh(folder)
    return folder_dict(folder)


@router.delete("/api/folders/{folder_id}")
def delete_folder(folder_id: str, request: Request, session: SessionDep) -> dict:
    folder = get_folder(session, folder_id)
    # its own documents (added through its folder) go with it; the Documents page's stay
    from .knowledge import remove_document

    for doc in session.exec(select(Document).where(Document.project_id == folder_id)).all():
        remove_document(request, session, doc)
    # the chats stay; they are just no longer in a folder
    session.exec(update(Chat).where(col(Chat.folder_id) == folder_id).values(folder_id=None))
    session.delete(folder)
    session.commit()
    return {"deleted": folder_id}
