"""Tasks page routes (Phase 10 item 74). The work is done by agent/tasks.py (TaskRunner)."""

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlmodel import col, select

from ..agent import tasks as service
from ..errors import AppError
from ..models import AgentTask, Chat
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


def _runner(request: Request) -> service.TaskRunner:
    return request.app.state.tasks


def _pending(request: Request, task_id: str) -> list[dict]:
    runner = _runner(request)
    return list(runner.pending.values()) if runner.task_id == task_id else []


@router.get("/api/agent/tasks")
def list_tasks(request: Request, session: SessionDep) -> list[dict]:
    rows = session.exec(select(AgentTask).order_by(col(AgentTask.created_at).desc()).limit(100))
    return [service.task_dict(t, _pending(request, t.id)) for t in rows]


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
    chat = session.get(Chat, task.chat_id)
    if chat:
        chat.active_leaf_id = None
        session.add(chat)
        session.flush()
        session.delete(chat)
    session.commit()
    return {"deleted": task_id}
