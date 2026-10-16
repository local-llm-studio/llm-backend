"""The tool registry. A tool's tier is fixed here, in code; nothing the model sends can change it.

Each tool has:
- `parameters`: the JSON schema sent to the model and enforced by schema.validate().
- `preview(args, ctx)`: what the backend will actually do (resolved paths, final URL, exact
  command), shown in the confirmation dialog. It raises AppError for anything not allowed.
  For T2 it also names the target `folder` and whether it would `overwrite`.
- `run(args, ctx)`: does it and returns text for the model (treated as untrusted data).
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from .config import AgentConfig

TIERS = ("T0", "T1", "T2", "T3")


@dataclass
class ToolContext:
    config: AgentConfig
    protected: list[str]
    chat_id: str
    # What the dialog showed (and the user approved). A tool that changes files computes its
    # preview again before acting and refuses if anything differs (CHANGED_SINCE_APPROVAL).
    approved_preview: dict | None = None
    # Phase 10 (T-14): SHA-256 of each file the model read (or wrote) in this turn or task, by
    # real path. edit_file changes only a file listed here and unchanged since. Shared by the
    # run's calls; None outside a run (then edit_file refuses).
    read_hashes: dict[str, str] | None = None


@dataclass
class Tool:
    name: str
    tier: str
    description: str
    parameters: dict
    run: Callable[[dict, ToolContext], Awaitable[str]]
    preview: Callable[[dict, ToolContext], dict] = field(default=lambda args, ctx: {})
    timeout: float = 30.0
    # Some tools are behind their own switch in Settings (run_command, web_fetch).
    enabled: Callable[[AgentConfig], bool] = field(default=lambda cfg: True)
    # Phase 10: a tool whose result is the model's own data (update_plan) does not taint the turn
    taints: bool = True
    # Phase 10: offered only in tasks (the Tasks page), never in a chat turn
    task_only: bool = False
    # Phase 12: runs in the open app (run_python); never in tasks or the readiness test
    client_side: bool = False

    def __post_init__(self) -> None:
        assert self.tier in TIERS, self.tier
        assert self.parameters.get("type") == "object"

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


REGISTRY: dict[str, Tool] = {}


def register(tool: Tool) -> Tool:
    REGISTRY[tool.name] = tool
    return tool


def available(config: AgentConfig, registry: dict[str, Tool] | None = None, task: bool = False) -> dict[str, Tool]:
    return {
        name: t
        for name, t in (REGISTRY if registry is None else registry).items()
        if t.enabled(config) and (task or not t.task_only) and not (task and t.client_side)
    }
