"""The permission rules (docs/AGENT_THREAT_MODEL.md §4). Pure functions: easy to test, no I/O.

gate()   — may any tool run at all? (master switch, the chat's toggle, administrator rights)
decide() — for one call: allow, ask the user, or deny.
"""

import json
from dataclasses import dataclass, field

from .config import AgentConfig
from .paths import is_within
from .tools import Tool

ALLOW, ASK, DENY = "allow", "ask", "deny"


@dataclass
class Turn:
    voice: bool = False  # the user message came from speech (T-2)
    tainted: bool = False  # untrusted content (tool results, document excerpts) is in the turn (T-3)


@dataclass
class Grants:
    """The "allow for this chat" choices, saved on the chat."""

    tools: set[str] = field(default_factory=set)  # T1 tool names
    folders: list[str] = field(default_factory=list)  # T2: writes inside these folders
    auto: bool = False  # Auto mode (T-15): T0 and T1 run without asking

    @classmethod
    def from_json(cls, text: str | None) -> "Grants":
        data = json.loads(text) if text else {}
        return cls(set(data.get("tools", [])), list(data.get("folders", [])), bool(data.get("auto", False)))

    def to_json(self) -> str:
        data = {"tools": sorted(self.tools), "folders": self.folders, "auto": self.auto}
        return json.dumps(data, ensure_ascii=False)


def gate(config: AgentConfig, chat_agent_mode: bool, elevated: bool) -> str | None:
    """The error code that blocks every tool, or None."""
    if elevated:
        return "AGENT_ADMIN_REFUSED"
    if not config.enabled or not chat_agent_mode:
        return "AGENT_DISABLED"
    return None


def decide(tool: Tool, preview: dict, config: AgentConfig, grants: Grants, turn: Turn) -> str:
    if tool.tier == "T3":
        return ASK  # every time; there is no setting that changes this
    if tool.tier == "T0" and not tool.taints:
        # Phase 10 update_plan: reads nothing and changes no file (the model's own checklist), so
        # neither taint nor the T0 policy has anything to guard
        return ALLOW
    if grants.auto and tool.tier == "T0":
        return ALLOW  # Auto mode: reading inside the roots sends nothing anywhere, even when tainted
    if turn.tainted:
        return ASK  # also in Auto mode for T1: an opened URL could carry tainted content off the PC
    if grants.auto and tool.tier == "T1":
        return ALLOW  # Auto mode: also in voice turns (the user chose it for this chat)
    if tool.tier == "T0":
        return ALLOW if config.policy["T0"] == "auto" else ASK
    if tool.tier == "T1":
        if turn.voice:
            return ASK
        return ALLOW if config.policy["T1"] == "chat" and tool.name in grants.tools else ASK
    if tool.tier == "T2":
        folder = preview.get("folder")
        if preview.get("overwrite") or not folder:
            return ASK  # an overwrite always shows its diff
        ok = config.policy["T2"] == "chat_folder" and any(is_within(folder, g) for g in grants.folders)
        return ALLOW if ok else ASK
    return DENY


def can_remember(tool: Tool, preview: dict, config: AgentConfig) -> bool:
    """Whether the dialog may offer "allow for this chat"."""
    if tool.tier == "T1":
        return config.policy["T1"] == "chat"
    if tool.tier == "T2":
        return config.policy["T2"] == "chat_folder" and bool(preview.get("folder"))
    return False


def remember(grants: Grants, tool: Tool, preview: dict) -> Grants:
    if tool.tier == "T1":
        grants.tools.add(tool.name)
    elif tool.tier == "T2" and preview.get("folder"):
        folder = preview["folder"]
        if not any(is_within(folder, g) for g in grants.folders):
            grants.folders.append(folder)
    return grants
