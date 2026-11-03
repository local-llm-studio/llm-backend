"""Task routes: a project's tasks (its Tasks tab, T-20c) and each task. The work is done by
agent/tasks.py (TaskRunner)."""

import os

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlmodel import col, select

from ..agent import tasks as service
from ..errors import AppError
from ..models import AgentTask, Chat, ChatFolder
from .deps import SessionDep

router = APIRouter()


class TaskBody(BaseModel):
    goal: str = Field(min_length=1, max_length=service.GOAL_CHARS)
    folder: str = Field(min_length=1, max_length=1024)
    provider: str = Field(pattern="^(ollama|lmstudio)$")
    model: str = Field(min_length=1, max_length=300)
    allow_edits: bool = False
    # start on a model that has not passed the readiness test (for testing only)
    force: bool = False


class ProjectTaskBody(BaseModel):
    goal: str = Field(min_length=1, max_length=service.GOAL_CHARS)
    subfolder: str = Field(default="", max_length=1024)  # inside the project's folder; "" = the folder itself
    provider: str = Field(pattern="^(ollama|lmstudio)$")
    model: str = Field(min_length=1, max_length=300)
    allow_edits: bool = False
    force: bool = False


def _runner(request: Request) -> service.TaskRunner:
    return request.app.state.tasks


def _pending(request: Request, task_id: str) -> list[dict]:
    runner = _runner(request)
    return list(runner.pending.values()) if runner.task_id == task_id else []


@router.get("/api/agent/tasks")
def list_tasks(request: Request, session: SessionDep) -> list[dict]:
    rows = session.exec(select(AgentTask).order_by(col(AgentTask.created_at).desc()).limit(100))
    return [service.task_dict(t, _pending(request, t.id)) for t in rows]


def _inside(path: str, root: str) -> bool:
    a, b = os.path.normcase(os.path.normpath(path)), os.path.normcase(os.path.normpath(root))
    try:
        return os.path.commonpath([a, b]) == b
    except ValueError:  # another drive
        return False


@router.get("/api/folders/{folder_id}/tasks")
def project_tasks(folder_id: str, request: Request, session: SessionDep) -> list[dict]:
    """The project's tasks, and older ones (from before tasks were in projects) whose folder is in
    the project's folder."""
    project = session.get(ChatFolder, folder_id)
    if project is None:
        raise AppError("FOLDER_NOT_FOUND", 404)
    rows = session.exec(
        select(AgentTask)
        .where((col(AgentTask.project_id) == folder_id) | col(AgentTask.project_id).is_(None))
        .order_by(col(AgentTask.created_at).desc())
        .limit(200)
    )
    root = project.root_path or ""
    mine = [t for t in rows if t.project_id == folder_id or (root and _inside(t.folder, root))]
    return [service.task_dict(t, _pending(request, t.id)) for t in mine[:100]]


@router.post("/api/folders/{folder_id}/tasks")
# async: the background task needs the event loop (a plain def runs in a worker thread)
async def create_project_task(folder_id: str, body: ProjectTaskBody, request: Request, session: SessionDep) -> dict:
    if session.get(ChatFolder, folder_id) is None:
        raise AppError("FOLDER_NOT_FOUND", 404)
    task_id = _runner(request).create(
        body.goal, body.subfolder, body.provider, body.model, body.allow_edits, body.force, project_id=folder_id
    )
    return get_task(task_id, request, session)


def delete_project_tasks(request: Request, session, folder_id: str) -> None:
    """A deleted project's tasks go with it (a running one must be stopped first)."""
    runner = _runner(request)
    tasks = session.exec(select(AgentTask).where(col(AgentTask.project_id) == folder_id)).all()
    if any(runner.task_id == t.id and runner.busy() for t in tasks):
        raise AppError("TASK_BUSY", 409)
    for task in tasks:
        _remove(session, task)


def _remove(session, task: AgentTask) -> None:
    chat = session.get(Chat, task.chat_id)
    if chat:
        chat.active_leaf_id = None
        session.add(chat)
        session.flush()
        session.delete(chat)  # the task, its tool calls and snapshots go with its chat


@router.post("/api/agent/tasks")
# async: the background task needs the event loop (a plain def runs in a worker thread)
async def create_task(body: TaskBody, request: Request, session: SessionDep) -> dict:
    task_id = _runner(request).create(body.goal, body.folder, body.provider, body.model, body.allow_edits, body.force)
    return get_task(task_id, request, session)


@router.get("/api/agent/tasks/{task_id}")
def get_task(task_id: str, request: Request, session: SessionDep) -> dict:
    task = session.get(AgentTask, task_id)
    if task is None:
        raise AppError("TASK_NOT_FOUND", 404, task_id=task_id)
    session.refresh(task)
    return service.task_dict(task, _pending(request, task_id))


@router.post("/api/agent/tasks/{task_id}/resume")
# async: the background task needs the event loop (a plain def runs in a worker thread)
async def resume_task(task_id: str, request: Request, session: SessionDep) -> dict:
    _runner(request).resume(task_id)
    return get_task(task_id, request, session)


@router.post("/api/agent/tasks/{task_id}/stop")
def stop_task(task_id: str, request: Request, session: SessionDep) -> dict:
    _runner(request).stop(task_id)
    return get_task(task_id, request, session)


@router.post("/api/agent/tasks/{task_id}/undo-all")
def undo_all(task_id: str, request: Request, session: SessionDep) -> dict:
    return _runner(request).undo_all(session, task_id)


@router.delete("/api/agent/tasks/{task_id}")
def delete_task(task_id: str, request: Request, session: SessionDep) -> dict:
    """The task and its chat (tool calls and snapshots go with it). Its files stay as they are."""
    runner = _runner(request)
    if runner.task_id == task_id and runner.busy():
        raise AppError("TASK_BUSY", 409)
    task = session.get(AgentTask, task_id)
    if task is None:
        raise AppError("TASK_NOT_FOUND", 404, task_id=task_id)
    _remove(session, task)
    session.commit()
    return {"deleted": task_id}
