"""Chat folders (chat list): create, rename, delete. A chat is in at most one folder
(chats.folder_id, set with PATCH /api/chats/{id}). Deleting a folder keeps its chats: they move out
of it."""

from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator
from sqlmodel import col, select, update

from ..errors import AppError
from ..models import Chat, ChatFolder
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


def folder_dict(f: ChatFolder) -> dict:
    return {"id": f.id, "name": f.name, "created_at": f.created_at.isoformat()}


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
def rename_folder(folder_id: str, body: FolderBody, session: SessionDep) -> dict:
    folder = get_folder(session, folder_id)
    folder.name = body.name
    session.add(folder)
    session.commit()
    session.refresh(folder)
    return folder_dict(folder)


@router.delete("/api/folders/{folder_id}")
def delete_folder(folder_id: str, session: SessionDep) -> dict:
    folder = get_folder(session, folder_id)
    # the chats stay; they are just no longer in a folder
    session.exec(update(Chat).where(col(Chat.folder_id) == folder_id).values(folder_id=None))
    session.delete(folder)
    session.commit()
    return {"deleted": folder_id}
