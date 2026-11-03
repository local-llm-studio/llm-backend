"""Chat folders, which are the projects: create, rename, set up, summarize, delete. A chat is in at
most one folder (chats.folder_id, set with PATCH /api/chats/{id}). Deleting a folder keeps its
chats (they move out of it) and deletes its own documents and memories."""

import json
import os
import re
import shutil
import time
import uuid
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from sqlmodel import col, delete, select, update

from ..agent import config as agent_config
from ..agent import paths as agent_paths
from ..errors import AppError
from ..models import AIProfile, Chat, ChatFolder, Document, Memory, ProjectNote, now
from ..providers import PROVIDERS
from ..services import attachments as attachments_service
from ..services import note_ai, project_summary
from .deps import SessionDep

router = APIRouter()
MAX_LINKS = 5  # linked projects of one project (a link counts on both sides)
MAX_ROLE_CHARS = 500
MAX_NOTE_CHARS = 100_000
MAX_DOC_CHARS = 2_000_000  # blocks as JSON are several times longer than their text
MAX_NOTE_IMAGE_BYTES = 10 * 1024**2
NOTE_FILE = re.compile(r"[0-9a-f]{32}\.(png|jpg|gif|webp)")  # the names this app gives
# a picture no note of its project shows any more is deleted only after this long (time to undo)
UNUSED_NOTE_FILE_S = 24 * 3600
NOTES_CHARS = 8_000  # of a project's notes, in its chats' system prompt
SUMMARY_CHARS = 1_500  # of a linked project's summary, in a chat's system prompt


class FolderBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)

    @field_validator("name")
    @classmethod
    def _trimmed(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("empty")
        return v


class ChatDefaults(BaseModel):
    provider: str | None = Field(default=None, max_length=20)
    model: str | None = Field(default=None, max_length=300)
    ai_id: str | None = Field(default=None, max_length=64)  # one of My AIs (then no provider / model)


class FolderPatch(BaseModel):
    """Rename, or set the project: instructions and the documents its chats search."""

    name: str | None = Field(default=None, min_length=1, max_length=80)
    instructions: str | None = Field(default=None, max_length=4000)
    document_ids: list[str] | None = Field(default=None, max_length=500)
    all_documents: bool | None = None  # True: back to every document
    # T-20: the project's folder on this PC for Agent mode; "" removes it
    root_path: str | None = Field(default=None, max_length=1000)
    icon: str | None = Field(default=None, max_length=16)  # one emoji; "" = the folder icon
    role: str | None = Field(default=None, max_length=MAX_ROLE_CHARS)  # its part of the work
    links: list[str] | None = Field(default=None, max_length=50)  # linked projects (both ways), at most MAX_LINKS
    defaults: ChatDefaults | None = None  # what its new chats start with; all empty = nothing

    @field_validator("name")
    @classmethod
    def _trimmed(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = " ".join(v.split())
        if not v:
            raise ValueError("empty")
        return v


class NoteBody(BaseModel):
    icon: str = Field(default="", max_length=16)
    title: str = Field(default="", max_length=200)
    body: str = Field(default="", max_length=MAX_NOTE_CHARS)
    doc: str | None = Field(default=None, max_length=MAX_DOC_CHARS)  # the editor's blocks (JSON)


class NoteAIBody(BaseModel):
    action: Literal["summarize", "continue", "improve", "translate"]
    text: str = Field(max_length=MAX_NOTE_CHARS)
    target: Literal["en", "lo", "th"] = "en"  # translate: into this language


class SummaryBody(BaseModel):
    lang: Literal["en", "lo", "th"] = "en"  # the summary's language (the app's)


def links(f: ChatFolder) -> list[str]:
    return json.loads(f.links_json) if f.links_json else []


def _set_links(f: ChatFolder, ids: list[str]) -> None:
    f.links_json = json.dumps(ids) if ids else None


def linked(session, f: ChatFolder | None) -> list[ChatFolder]:
    """The projects linked to this one (that still exist)."""
    if f is None:
        return []
    found = [session.get(ChatFolder, i) for i in links(f)]
    return [x for x in found if x is not None]


def project_documents(session, f: ChatFolder | None) -> list[str] | None:
    """What a project's chats search: its documents, and those of its linked projects. None = every
    document of the Documents page (and then the linked projects' own ones as well)."""
    own = document_ids(f) if f else None
    others = linked(session, f)
    if not others:
        return own
    if own is None:
        own = [d.id for d in session.exec(select(Document).where(col(Document.project_id).is_(None)))]
    extra: list[str] = []
    for o in others:
        mine = document_ids(o)
        extra += mine if mine is not None else []
        extra += [d.id for d in session.exec(select(Document).where(Document.project_id == o.id))]
    return list(dict.fromkeys([*own, *extra]))


def defaults(f: ChatFolder) -> dict:
    return json.loads(f.defaults_json) if f.defaults_json else {}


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
        "icon": f.icon,
        "role": f.role,
        "defaults": defaults(f),
        "summary": f.summary,
        "summary_at": f.summary_at.isoformat() if f.summary_at else None,
        "links": links(f),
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
    if body.icon is not None:
        folder.icon = "".join(body.icon.split())
    if body.role is not None:
        folder.role = " ".join(body.role.split())
    if body.defaults is not None:
        d = body.defaults
        if d.ai_id and session.get(AIProfile, d.ai_id) is None:
            raise AppError("AI_NOT_FOUND", 404, ai_id=d.ai_id)
        if d.provider and d.provider not in PROVIDERS:
            raise AppError("UNKNOWN_PROVIDER", provider=d.provider)
        # My AI decides the model itself; a model needs its provider
        kept = {"ai_id": d.ai_id} if d.ai_id else {k: v for k, v in (("provider", d.provider), ("model", d.model)) if v}
        folder.defaults_json = json.dumps(kept) if kept else None
    if body.links is not None:
        # a link goes both ways: the other projects gain or lose this one too
        wanted = [i for i in dict.fromkeys(body.links) if i != folder.id and session.get(ChatFolder, i) is not None]
        if len(wanted) > MAX_LINKS:
            raise AppError("PROJECT_LINKS_FULL", 409, project=folder.name, max=MAX_LINKS)
        for added in set(wanted) - set(links(folder)):
            other = session.get(ChatFolder, added)
            if len(links(other)) >= MAX_LINKS:  # the other side would go over too
                raise AppError("PROJECT_LINKS_FULL", 409, project=other.name, max=MAX_LINKS)
        for gone in set(links(folder)) - set(wanted):
            other = session.get(ChatFolder, gone)
            if other is not None:
                _set_links(other, [i for i in links(other) if i != folder.id])
                session.add(other)
        for added in set(wanted) - set(links(folder)):
            other = session.get(ChatFolder, added)
            _set_links(other, [*links(other), folder.id])
            session.add(other)
        _set_links(folder, wanted)
    if body.all_documents:
        folder.document_ids_json = None
    elif body.document_ids is not None:
        known = {d.id for d in session.exec(select(Document).where(col(Document.id).in_(body.document_ids)))}
        folder.document_ids_json = json.dumps([i for i in dict.fromkeys(body.document_ids) if i in known])
    session.add(folder)
    session.commit()
    session.refresh(folder)
    return folder_dict(folder)


@router.post("/api/folders/{folder_id}/summary")
async def summarize_folder(folder_id: str, body: SummaryBody, session: SessionDep) -> dict:
    """Only on the user's click; the model is the project's own for new chats, else its newest chat's."""
    folder = get_folder(session, folder_id)
    folder.summary = await project_summary.summarize(session, folder, defaults(folder), body.lang)
    folder.summary_at = now()
    session.add(folder)
    session.commit()
    session.refresh(folder)
    return folder_dict(folder)


def notes_text(session, folder_id: str) -> str:
    """The project's notes for a chat's system prompt: newest first, as long as they fit."""
    rows = session.exec(
        select(ProjectNote).where(ProjectNote.project_id == folder_id).order_by(col(ProjectNote.updated_at).desc())
    )
    parts, used = [], 0
    for n in rows:
        part = f"## {n.title or 'Untitled'}\n{n.body.strip()}".strip()
        if used + len(part) > NOTES_CHARS:
            break
        parts.append(part)
        used += len(part)
    return "\n\n".join(parts)


def note_dict(n: ProjectNote) -> dict:
    return {
        "id": n.id,
        "project_id": n.project_id,
        "icon": n.icon,
        "title": n.title,
        "body": n.body,
        "doc": n.doc_json,
        "created_at": n.created_at.isoformat(),
        "updated_at": n.updated_at.isoformat(),
    }


def _note(session, note_id: str) -> ProjectNote:
    note = session.get(ProjectNote, note_id)
    if note is None:
        raise AppError("NOTE_NOT_FOUND", 404, note_id=note_id)
    return note


@router.get("/api/folders/{folder_id}/notes")
def list_notes(folder_id: str, session: SessionDep) -> list[dict]:
    get_folder(session, folder_id)
    rows = session.exec(
        select(ProjectNote).where(ProjectNote.project_id == folder_id).order_by(col(ProjectNote.updated_at).desc())
    )
    return [note_dict(n) for n in rows]


@router.post("/api/folders/{folder_id}/notes")
def create_note(folder_id: str, body: NoteBody, session: SessionDep) -> dict:
    get_folder(session, folder_id)
    note = ProjectNote(
        project_id=folder_id,
        icon="".join(body.icon.split()),
        title=body.title.strip(),
        body=body.body,
        doc_json=body.doc,
    )
    session.add(note)
    session.commit()
    session.refresh(note)
    return note_dict(note)


@router.put("/api/notes/{note_id}")
def update_note(note_id: str, body: NoteBody, request: Request, session: SessionDep) -> dict:
    note = _note(session, note_id)
    note.title, note.body, note.updated_at = body.title.strip(), body.body, now()
    note.icon = "".join(body.icon.split())
    if body.doc is not None:
        note.doc_json = body.doc
    session.add(note)
    session.commit()
    session.refresh(note)
    prune_note_files(request, session, note.project_id)
    return note_dict(note)


@router.delete("/api/notes/{note_id}")
def delete_note(note_id: str, request: Request, session: SessionDep) -> dict:
    note = _note(session, note_id)
    project_id = note.project_id
    session.delete(note)
    session.commit()
    prune_note_files(request, session, project_id)
    return {"deleted": note_id}


def prune_note_files(request: Request, session, folder_id: str) -> int:
    """Delete the project's note pictures that none of its notes shows any more (and that are older
    than UNUSED_NOTE_FILE_S, so a picture removed by mistake can still be put back). Only names this
    app gives, in this project's own folder. Returns how many went."""
    folder = note_files_dir(request, folder_id)
    if not folder.is_dir():
        return 0
    texts = session.exec(select(ProjectNote.body, ProjectNote.doc_json).where(ProjectNote.project_id == folder_id))
    used = set()
    for body, doc in texts:
        used.update(re.findall(r"[0-9a-f]{32}\.(?:png|jpg|gif|webp)", f"{body}\n{doc or ''}"))
    old = time.time() - UNUSED_NOTE_FILE_S
    gone = 0
    for path in folder.iterdir():
        if not NOTE_FILE.fullmatch(path.name) or not path.is_file():
            continue
        if path.name in used:
            os.utime(path)  # still shown: its time is "last seen in a note", so a day counts from its removal
        elif path.stat().st_mtime < old:
            path.unlink(missing_ok=True)
            gone += 1
    return gone


@router.post("/api/notes/{note_id}/ai")
async def note_ai_help(note_id: str, body: NoteAIBody, session: SessionDep) -> dict:
    """Summarize, continue, improve or translate a note's text (only on the user's click)."""
    note = _note(session, note_id)
    folder = get_folder(session, note.project_id)
    return {"text": await note_ai.help_with(session, folder, defaults(folder), body.action, body.text, body.target)}


def note_files_dir(request: Request, folder_id: str):
    return request.app.state.cfg.data_dir / "notes" / folder_id


@router.post("/api/folders/{folder_id}/note-files")
async def upload_note_file(folder_id: str, request: Request, session: SessionDep) -> dict:
    """A picture put in a note: kept on this PC (pictures only, checked by their bytes, without
    their metadata such as the place a photo was taken)."""
    get_folder(session, folder_id)
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_NOTE_IMAGE_BYTES:
            raise AppError("FILE_TOO_LARGE", limit=MAX_NOTE_IMAGE_BYTES)
    image = attachments_service.sniff_image(bytes(data))
    if not image:
        raise AppError("FILE_TYPE_NOT_SUPPORTED", ext="?")
    mime, ext = image
    ext = ".jpg" if ext == ".jpeg" else ext
    name = f"{uuid.uuid4().hex}{ext}"
    folder = note_files_dir(request, folder_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(attachments_service.strip_metadata(bytes(data), mime))
    return {"url": f"/api/note-files/{folder_id}/{name}"}


@router.get("/api/note-files/{folder_id}/{name}")
def note_file(folder_id: str, name: str, request: Request) -> FileResponse:
    if not NOTE_FILE.fullmatch(name) or not re.fullmatch(r"[0-9a-f]{32}", folder_id):
        raise AppError("NOTE_FILE_NOT_FOUND", 404)
    path = note_files_dir(request, folder_id) / name
    if not path.is_file():
        raise AppError("NOTE_FILE_NOT_FOUND", 404)
    mime = {"png": "image/png", "jpg": "image/jpeg", "gif": "image/gif", "webp": "image/webp"}[name.rsplit(".", 1)[1]]
    headers = {"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'"}
    return FileResponse(path, media_type=mime, headers=headers)


@router.delete("/api/folders/{folder_id}")
def delete_folder(folder_id: str, request: Request, session: SessionDep) -> dict:
    folder = get_folder(session, folder_id)
    # its tasks go with it (refused while one runs); its own documents (added through its folder)
    # too; the Documents page's stay
    from .knowledge import remove_document
    from .tasks import delete_project_tasks

    delete_project_tasks(request, session, folder_id)

    for doc in session.exec(select(Document).where(Document.project_id == folder_id)).all():
        remove_document(request, session, doc)
    # its own memories and notes were only for it
    session.exec(delete(Memory).where(col(Memory.project_id) == folder_id))
    session.exec(delete(ProjectNote).where(col(ProjectNote.project_id) == folder_id))
    shutil.rmtree(note_files_dir(request, folder_id), ignore_errors=True)
    for other in linked(session, folder):  # no link left pointing at it
        _set_links(other, [i for i in links(other) if i != folder_id])
        session.add(other)
    # the chats stay; they are just no longer in a folder
    session.exec(update(Chat).where(col(Chat.folder_id) == folder_id).values(folder_id=None))
    session.delete(folder)
    session.commit()
    return {"deleted": folder_id}
