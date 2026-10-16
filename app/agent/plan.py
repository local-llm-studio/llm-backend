"""update_plan (Phase 10 item 74): the model keeps its plan for a task as a checklist.

T0, only offered in tasks (task_only), changes no file and does not taint the turn: what it
stores is the model's own text, shown to the user on the Tasks page.
"""

import json

from sqlmodel import Session, select

from ..db import get_engine
from ..errors import AppError
from ..models import AgentTask
from .tools import Tool, ToolContext, register

MAX_ITEMS = 50
MAX_TEXT = 200
STATUSES = ("todo", "doing", "done")


def _items(args: dict) -> list[dict]:
    items = args["items"]
    if not items or len(items) > MAX_ITEMS:
        raise AppError("INVALID_TOOL_ARGS", field="items", reason="count")
    out = []
    for item in items:
        if not isinstance(item, dict):
            raise AppError("INVALID_TOOL_ARGS", field="items", reason="not_object")
        text = str(item.get("text", "")).strip()[:MAX_TEXT]
        status = item.get("status", "todo")
        if not text or status not in STATUSES:
            raise AppError("INVALID_TOOL_ARGS", field="items", reason="item")
        out.append({"text": text, "status": status})
    return out


def _preview(args: dict, ctx: ToolContext) -> dict:
    items = _items(args)
    return {"items": len(items), "done": sum(i["status"] == "done" for i in items)}


async def _run(args: dict, ctx: ToolContext) -> str:
    items = _items(args)
    with Session(get_engine()) as s:
        task = s.exec(select(AgentTask).where(AgentTask.chat_id == ctx.chat_id)).first()
        if task is None:
            raise AppError("TASK_NOT_FOUND", 404, chat_id=ctx.chat_id)
        task.plan_json = json.dumps(items, ensure_ascii=False)
        s.add(task)
        s.commit()
    done = sum(i["status"] == "done" for i in items)
    return f"Plan saved: {done} of {len(items)} done."


register(
    Tool(
        "update_plan",
        "T0",
        "Keep your plan for this task as a checklist the user can see. Send the whole list each "
        "time, each item with a short text and a status: todo, doing or done. Update it when you "
        "start or finish a step.",
        {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "maxLength": MAX_TEXT},
                            "status": {"type": "string", "enum": list(STATUSES)},
                        },
                        "required": ["text", "status"],
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        },
        run=_run,
        preview=_preview,
        timeout=10.0,
        taints=False,
        task_only=True,
    )
)
