"""Agent settings (Settings → Agent), kept in one row of the settings table.

The key is not in routers/settings.DEFAULTS, so the general PATCH /api/settings cannot change
it; only PUT /api/agent/settings can, with the checks below (T-11).
"""

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sqlmodel import Session

from ..errors import AppError
from ..models import SettingRow, new_id
from . import paths

KEY = "agent.config"
MAX_ROOTS = 20
MAX_APPS = 30
MAX_PROTECTED = 50
# The strongest policy each tier may be set to (T3 always asks: it has no choice).
POLICY_CHOICES = {"T0": ("ask", "auto"), "T1": ("ask", "chat"), "T2": ("ask", "chat_folder")}


# integer settings and their ranges (max_steps is per chat turn; the others are Phase 10 tasks)
TASK_LIMITS = {
    "max_steps": (1, 20),
    "max_task_steps": (1, 200),
    "max_task_minutes": (5, 480),
    "ready_percent": (50, 100),
}


@dataclass
class AgentConfig:
    enabled: bool = False  # the master switch: off stops everything (kill switch)
    roots: list[str] = field(default_factory=list)
    apps: list[dict] = field(default_factory=list)  # {"id", "name", "path"}
    policy: dict[str, str] = field(default_factory=lambda: {t: "ask" for t in POLICY_CHOICES})
    max_steps: int = 8
    run_command: bool = False
    web_fetch: bool = False
    # Phase 14 item 116 (threat model T-22): the agent's own browser; off until the user turns it on
    browser: bool = False
    # Phase 10 tasks (threat model T-8): tool calls and minutes per task; the share of the
    # readiness test a model must pass before tasks run on it (a heuristic)
    max_task_steps: int = 100
    max_task_minutes: int = 60
    ready_percent: int = 80
    # spotify_play (threat model T-15): the user's own Spotify developer app. The secret never
    # leaves the backend: GET /api/agent shows only whether it is set.
    spotify_client_id: str = ""
    spotify_client_secret: str = ""
    # Phase 12 connectors (threat model T-16): a Notion internal integration token; never shown
    notion_token: str = ""
    # protected folders (T-11): the user's own, and built-in ones turned off (never the locked ones)
    protected_extra: list[str] = field(default_factory=list)
    protected_off: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def read(session: Session) -> AgentConfig:
    row = session.get(SettingRow, KEY)
    cfg = AgentConfig()
    if row is None:
        return cfg
    data = json.loads(row.value_json)
    for key in asdict(cfg):
        if key in data:
            setattr(cfg, key, data[key])
    cfg.policy = {t: cfg.policy.get(t, "ask") for t in POLICY_CHOICES}
    return cfg


SPOTIFY_KEY = re.compile(r"[0-9a-f]{32}")  # Client ID and Client Secret: 32 hex characters
NOTION_TOKEN = re.compile(r"(secret_|ntn_)[A-Za-z0-9]{20,100}")  # Notion internal integration tokens


def public(cfg: AgentConfig) -> dict:
    """The settings as the UI sees them: the Spotify secret is replaced by whether it is set."""
    data = cfg.to_dict()
    data["spotify_client_secret"] = ""
    data["spotify_secret_set"] = bool(cfg.spotify_client_secret)
    data["notion_token"] = ""
    data["notion_token_set"] = bool(cfg.notion_token)
    return data


def _bad(key: str) -> AppError:
    return AppError("INVALID_SETTING", key=f"agent.{key}")


def _check_app(item: Any, data_dir: Path) -> dict:
    """An app the agent may start (open_app). Programs normally live in Program Files or
    AppData, so only the app's own data and code folders are refused."""
    if not isinstance(item, dict):
        raise _bad("apps")
    name, path = str(item.get("name", "")).strip(), str(item.get("path", "")).strip()
    if not 1 <= len(name) <= 60:
        raise _bad("apps")
    p = paths.check_syntax(path)
    if not os.path.splitdrive(p)[0] or not p.lower().endswith(".exe"):
        raise AppError("APP_NOT_ALLOWED", path=path[:300], reason="not_exe")
    try:
        real = os.path.realpath(p, strict=True)
    except OSError as e:
        raise AppError("PATH_NOT_FOUND", 404, path=path[:300]) from e
    if not os.path.isfile(real) or not real.lower().endswith(".exe") or not paths.is_local_drive(real):
        raise AppError("APP_NOT_ALLOWED", path=path[:300], reason="not_exe")
    if any(paths.is_within(real, os.path.realpath(str(f))) for f in (data_dir, paths.APP_CODE)):
        raise AppError("APP_NOT_ALLOWED", path=path[:300], reason="protected")
    return {"id": str(item.get("id") or new_id())[:40], "name": name, "path": real}


def write(
    session: Session, changes: dict[str, Any], protected: list[str], data_dir: Path, elevated: bool
) -> AgentConfig:
    cfg = read(session)
    for key, value in changes.items():
        if key == "enabled":
            if not isinstance(value, bool):
                raise _bad(key)
            if value and elevated:
                raise AppError("AGENT_ADMIN_REFUSED", 403)
            cfg.enabled = value
        elif key in ("run_command", "web_fetch", "browser"):
            if not isinstance(value, bool):
                raise _bad(key)
            setattr(cfg, key, value)
        elif key in ("spotify_client_id", "spotify_client_secret"):
            value = value.strip().lower() if isinstance(value, str) else value
            if not isinstance(value, str) or (value and not SPOTIFY_KEY.fullmatch(value)):
                raise _bad(key)
            setattr(cfg, key, value)
        elif key == "notion_token":
            value = value.strip() if isinstance(value, str) else value
            if not isinstance(value, str) or (value and not NOTION_TOKEN.fullmatch(value)):
                raise _bad(key)
            cfg.notion_token = value
        elif key in TASK_LIMITS:
            low, high = TASK_LIMITS[key]
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise _bad(key)
            setattr(cfg, key, value)
        elif key == "policy":
            if not isinstance(value, dict) or any(value.get(t, "ask") not in POLICY_CHOICES[t] for t in POLICY_CHOICES):
                raise _bad(key)
            if set(value) - set(POLICY_CHOICES):
                raise _bad(key)
            cfg.policy = {t: value.get(t, cfg.policy[t]) for t in POLICY_CHOICES}
        elif key == "roots":
            if not isinstance(value, list) or len(value) > MAX_ROOTS:
                raise _bad(key)
            roots: list[str] = []
            for raw in value:
                real = paths.check_root(str(raw), paths.effective_protected(protected, cfg), data_dir)
                if not any(os.path.normcase(real) == os.path.normcase(r) for r in roots):
                    roots.append(real)
            cfg.roots = roots
        elif key == "apps":
            if not isinstance(value, list) or len(value) > MAX_APPS:
                raise _bad(key)
            cfg.apps = [_check_app(item, data_dir) for item in value]
        elif key == "protected_extra":
            if not isinstance(value, list) or len(value) > MAX_PROTECTED:
                raise _bad(key)
            extra: list[str] = []
            for raw in value:
                p = paths.check_syntax(str(raw))
                if not os.path.splitdrive(p)[0]:
                    raise paths.deny(str(raw), "not_absolute")
                real = os.path.realpath(p)  # it need not exist yet: protecting is always safe
                if not any(os.path.normcase(real) == os.path.normcase(e) for e in extra):
                    extra.append(real)
            cfg.protected_extra = extra
        elif key == "protected_off":
            # only built-in folders, and never the locked ones (the app's data and code, Windows)
            locked = paths.locked_folders(data_dir)
            if not isinstance(value, list) or len(value) > MAX_PROTECTED:
                raise _bad(key)
            off: list[str] = []
            for raw in value:
                match = next((b for b in protected if os.path.normcase(b) == os.path.normcase(str(raw))), None)
                if match is None:
                    raise _bad(key)
                if any(os.path.normcase(match) == os.path.normcase(f) for f in locked):
                    raise AppError("PATH_NOT_ALLOWED", 403, path=match[:300], reason="locked")
                if match not in off:
                    off.append(match)
            cfg.protected_off = off
        else:
            raise AppError("UNKNOWN_SETTING", key=f"agent.{key}")
    session.merge(SettingRow(key=KEY, value_json=json.dumps(cfg.to_dict(), ensure_ascii=False)))
    session.commit()
    return cfg
