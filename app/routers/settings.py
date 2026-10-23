"""App-wide settings stored as key -> JSON value. Unknown keys are rejected."""

import json
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel
from sqlmodel import Session, select

from .. import config, data_location
from ..errors import AppError
from ..models import SettingRow
from ..security import validate_base_url
from ..voice.models import WHISPER_SIZES
from .deps import SessionDep

router = APIRouter()

# An Electron accelerator: one or more modifiers, then one key (e.g. Ctrl+Alt+M, Ctrl+Shift+F9).
SHORTCUT = re.compile(r"^((Ctrl|Alt|Shift|Super)\+){1,3}([A-Z0-9]|F([1-9]|1[0-2])|Space)$")

DEFAULTS: dict[str, Any] = {
    "ui.language": "en",
    "ui.theme": "system",
    # Header mode switcher: the last mode and the last page in each mode (UI preferences only)
    "ui.mode": "chat",
    "ui.page.chat": "chat",
    "ui.page.studio": "overview",
    # Chat page: the chat settings panel on the right is shown (the header button hides it)
    "ui.chat_panel": True,
    "providers.ollama.base_url": "http://localhost:11434",
    "providers.lmstudio.base_url": "http://localhost:1234",
    # Phase 13: how long Ollama keeps the chat model loaded after a reply (loading it again is slow)
    "providers.ollama.keep_alive": "30m",
    "storage.save_to_files": True,
    "chat.last_system_prompt": "",
    "chat.last_provider": "ollama",
    "chat.last_model": "",
    # name new chats with the model after the first reply
    "chat.auto_title": True,
    # Phase 11: new chats start with "Search the web" on (the model decides per question)
    "chat.web_search": True,
    # how many web pages one answer reads, and a research report in all (Settings > General)
    "web.pages": 3,
    "web.research_pages": 8,
    # Phase 13 (user's choice 2026-10-17): new chats answer at once and use no memories; only
    # web search is on. Each chat can still switch these in the message box.
    # Phase 14: new chats think "auto" (only when the question needs it), "on" or "off"
    "chat.think_mode": "auto",
    "chat.use_memory": False,
    # how answers are laid out: "rich" (tables, lists, headings when they help) or "plain"
    "chat.answer_style": "rich",
    # Phase 12: three suggested next questions under the last answer
    "chat.followups": True,
    # Phase 13: the model picks a fitting skill for each message (/name always works)
    "skills.auto": True,
    # fold older messages into a summary when a chat nears the context limit
    "chat.auto_summarize": True,
    # Knowledge page: one embedding model for all documents
    "rag.embed_provider": "ollama",
    "rag.embed_model": "",
    "rag.top_k": 4,
    # Desktop app (Electron shell): tray, start with Windows, global mic shortcut ("" = off)
    "desktop.close_to_tray": True,
    "desktop.start_with_windows": False,
    "desktop.mic_shortcut": "Ctrl+Alt+M",
    # Update check: off by default; when on, only the app version is sent to this feed
    "updates.enabled": False,
    "updates.feed_url": "https://api.github.com/repos/Tompmk/local-llm-studio-download/releases/latest",
    "updates.last_check": "",
    # First-run setup wizard was completed or skipped
    "app.setup_done": False,
    # Long-term memory: the model may suggest facts to remember (the user still decides). Off by
    # default: it adds a note to every system prompt, and small models rarely use it.
    "memory.propose": False,
    # My AI: where each AI's folder goes ("" = LM Studio's models folder/my-ai, else DATA_DIR/ais)
    "myai.folder": "",
    # Python of the training environment ("" = DATA_DIR/.venv-train)
    "training.python": "",
    # Training risks (heuristics, cautious defaults): fewer conversations than this is high risk;
    # seeing each conversation more often than this is high risk (more than 3 is a warning)
    "training.min_records": 50,
    "training.max_passes": 10,
    # Phase 15 forgetting check: a category that drops by more than this many points is flagged
    "training.forget_warn_points": 10,
    # Phase 17: one written form for Lao spellings in the training data (training/lao_text.py)
    "training.lao_normalize": True,
    # Backups (Settings > Backup): "" = DATA_DIR/backups
    "backup.folder": "",
    "backup.schedule": "off",
    "backup.keep": 7,
    "backup.include_chat_logs": True,
    "backup.include_knowledge": False,
    "backup.include_attachments": True,
    # Phase 17 (to move to another PC): Voice Studio, generated images, My AI folders (+ GGUF files).
    # Voices are a named person's recordings: off unless the user ticks it (they were never backed up before)
    "backup.include_voices": False,
    "backup.include_images": False,
    "backup.include_myai": False,
    "backup.include_myai_models": False,
    "backup.last_scheduled": "",
    "voice.whisper_model": config.settings.whisper_model,
    # where speech recognition and the voice engines run: "auto" (GPU when it has room), "gpu", "cpu"
    "voice.device": "auto",
    "voice.idle_unload_minutes": 15,
    "voice.language": "auto",
    "voice.auto_send": True,
    # "press": click Speak to start, click again to send; "always": hands-free conversation
    "voice.mic_mode": "press",
    # how easily hands-free mode treats sound as speech
    "voice.mic_sensitivity": "medium",
    "voice.read_aloud": False,
    # read-aloud speed for every voice (MMS-TTS, Voice Studio voices, the browser); 1.0 = normal
    "voice.speed": 1.0,
    # Hands-free: turn off after this many minutes without speech (0 = never); talk over replies
    "voice.handsfree_idle_minutes": 10,
    "voice.barge_in": True,  # Phase 14: talking over a reply stops it, like the big voice apps
    # Phase 13 (rule V-1): listen for a wake phrase while the app runs; off until switched on,
    # and it stays off after a restart
    "voice.wake_word": False,
    "voice.wake_phrase": "Hey",
    # the user's own phrases that end a voice conversation, besides the built-in ones (comma list)
    "voice.close_phrases": "",
    # the dedicated chat the wake phrase talks in (made on first use; "" = none yet)
    "voice.wake_chat": "",
    # Phase 14 item 115 (T-21): phone over home Wi-Fi; switched in Settings with /api/remote/start
    "remote.enabled": False,
    "remote.port": 8766,
    # Phase 14 item 114: tesseract.exe when it is not in the usual folders ("" = look for it)
    "ocr.tesseract_path": "",
    # Voice Studio take length checks (heuristics; a take outside them is flagged, never rejected)
    "voices.take_min_s": 1,
    "voices.take_max_s": 20,
    # reading speed used to estimate how long a script takes to read (characters per second; a heuristic)
    "voices.read_chars_per_s": 10,
    # Voice Studio: offer the speech-recognition hint per language (weak in Lao; a hint only)
    "voices.asr_hint.lo": True,
    "voices.asr_hint.th": True,
    "voices.asr_hint.en": True,
    # Voice Studio V7: the voice model that reads each language ("" = the current voice)
    "voice.speaker.lo": "",
    "voice.speaker.th": "",
    "voice.speaker.en": "",
}

CHOICES = {
    "ui.language": {"en", "lo", "th"},
    "ui.theme": {"system", "light", "dark"},
    "ui.mode": {"chat", "studio"},
    "ui.page.chat": {"chat", "projects", "memory", "knowledge", "review", "models", "customize"},
    "providers.ollama.keep_alive": {"5m", "30m", "2h", "24h"},
    "ui.page.studio": {"overview", "myai", "data", "voices", "compare", "evals", "stats", "tasks"},
    "voice.whisper_model": set(WHISPER_SIZES),
    "voice.device": {"auto", "gpu", "cpu"},
    "voice.idle_unload_minutes": {0, 5, 15, 60},  # 0 = never
    "voice.language": {"auto", "lo", "th", "en"},
    "voice.mic_mode": {"press", "always"},
    "voice.mic_sensitivity": {"low", "medium", "high"},
    "voice.speed": {0.75, 0.9, 1.0, 1.15, 1.3, 1.5},
    "voice.handsfree_idle_minutes": {0, 5, 10, 30},
    "voices.take_min_s": {1, 2, 3},
    "voices.take_max_s": {10, 15, 20, 30},
    "voices.read_chars_per_s": {6, 8, 10, 12, 15},
    "rag.embed_provider": {"ollama", "lmstudio"},
    "rag.top_k": {2, 4, 6, 8},
    "web.pages": {3, 5, 8, 10},
    "web.research_pages": {4, 8, 12, 16},
    "chat.answer_style": {"rich", "plain"},
    "chat.think_mode": {"off", "auto", "on"},
    "backup.schedule": {"off", "daily", "weekly"},
    "backup.keep": {3, 7, 14, 30},
    "training.min_records": {10, 20, 50, 100, 200},
    "training.max_passes": {3, 5, 10, 20},
    "training.forget_warn_points": {5, 10, 15, 20},
}


def read_all(session: Session) -> dict[str, Any]:
    values = dict(DEFAULTS)
    old_think = None
    stored: set[str] = set()
    for row in session.exec(select(SettingRow)):
        stored.add(row.key)
        if row.key in DEFAULTS:
            values[row.key] = json.loads(row.value_json)
        elif row.key == "chat.think_first":
            old_think = json.loads(row.value_json)  # Phase 13's switch, before "auto" existed
    if old_think is not None and "chat.think_mode" not in stored:
        # "always think" stays on; "answer at once" becomes auto, which still answers small talk at once
        values["chat.think_mode"] = "on" if old_think else "auto"
    if values["voice.whisper_model"] in ("tiny", "base"):  # no longer offered (too weak for Lao)
        values["voice.whisper_model"] = "small"
    return values


def _clean(key: str, value: Any, host_allowlist: list[str]) -> Any:
    if key not in DEFAULTS:
        raise AppError("UNKNOWN_SETTING", key=key)
    if key in CHOICES and (isinstance(value, bool) or value not in CHOICES[key]):
        raise AppError("INVALID_SETTING", key=key)
    if key == "voice.speed":
        return float(value)  # JSON 1 and 1.0 are the same speed
    if key.endswith(".base_url"):
        return validate_base_url(str(value), host_allowlist)
    if key == "updates.feed_url":
        from ..services.updates import check_feed_url

        return check_feed_url(str(value))
    if key == "desktop.mic_shortcut" and value:
        if not isinstance(value, str) or not SHORTCUT.match(value):
            raise AppError("INVALID_SETTING", key=key)
        return value
    if key.startswith("voice.speaker.") and value:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
            raise AppError("INVALID_SETTING", key=key)
        return value
    if key == "training.python" and value:
        exe = Path(str(value))
        if not exe.is_absolute() or not exe.is_file() or not exe.name.lower().startswith("python"):
            raise AppError("INVALID_SETTING", key=key)
        return str(exe)
    if key == "ocr.tesseract_path" and value:
        exe = Path(str(value))
        if not exe.is_absolute() or not exe.is_file() or not exe.name.lower().startswith("tesseract"):
            raise AppError("INVALID_SETTING", key=key)
        return str(exe)
    if key == "voice.wake_chat":
        if not isinstance(value, str) or (value and not re.fullmatch(r"[0-9a-f]{32}", value)):
            raise AppError("INVALID_SETTING", key=key)
        return value
    if key == "voice.wake_phrase":
        # one or more phrases, separated by commas ("Hello, ສະບາຍດີ"): up to 5, each 1-40 characters
        text = str(value) if isinstance(value, str) else ""
        phrases = [" ".join(p.split()) for p in text.split(",") if p.strip()]
        if not 1 <= len(phrases) <= 5 or any(len(p) > 40 for p in phrases):
            raise AppError("INVALID_SETTING", key=key)
        return ", ".join(dict.fromkeys(phrases))  # the same phrase once
    if key == "voice.close_phrases":
        # up to 10, each 1-40 characters; empty: only the built-in ones
        text = str(value) if isinstance(value, str) else None
        if text is None:
            raise AppError("INVALID_SETTING", key=key)
        phrases = [" ".join(p.split()) for p in text.split(",") if p.strip()]
        if len(phrases) > 10 or any(len(p) > 40 for p in phrases):
            raise AppError("INVALID_SETTING", key=key)
        return ", ".join(dict.fromkeys(phrases))
    if key in ("backup.folder", "myai.folder") and value:
        folder = Path(str(value))
        if not folder.is_absolute() or not folder.is_dir():
            raise AppError("INVALID_SETTING", key=key)
        return str(folder)
    if isinstance(value, bool) != isinstance(DEFAULTS[key], bool) or not isinstance(value, type(DEFAULTS[key])):
        raise AppError("INVALID_SETTING", key=key)
    return value


def write(session: Session, changes: dict[str, Any], host_allowlist: list[str]) -> None:
    # Validate everything first so a bad value does not leave a half-applied update.
    cleaned = {k: _clean(k, v, host_allowlist) for k, v in changes.items()}
    for key, value in cleaned.items():
        session.merge(SettingRow(key=key, value_json=json.dumps(value, ensure_ascii=False)))
    session.commit()


@router.get("/api/settings")
def get_settings(request: Request, session: SessionDep) -> dict:
    return {"values": read_all(session), "data_dir": str(request.app.state.cfg.data_dir)}


@router.patch("/api/settings")
def patch_settings(changes: dict[str, Any], request: Request, session: SessionDep) -> dict:
    was_saving = read_all(session)["storage.save_to_files"]
    write(session, changes, request.app.state.cfg.host_allowlist)
    if changes.get("storage.save_to_files") is True and not was_saving:
        # Switched back on: bring chat_logs up to date with everything saved meanwhile.
        from ..db import get_engine
        from ..services import chatlogs

        chatlogs.sync_all(get_engine(), request.app.state.cfg.chat_logs_dir)
    return {"values": read_all(session), "data_dir": str(request.app.state.cfg.data_dir)}


class DataDirBody(BaseModel):
    path: str
    move: bool = True


@router.get("/api/data-location")
def get_data_location(request: Request) -> dict:
    cfg = request.app.state.cfg
    pointer = data_location.read_pointer(cfg.location_file)
    pending = pointer.get("data_dir") if pointer.get("data_dir") and Path(pointer["data_dir"]) != cfg.data_dir else None
    return {
        "current": str(cfg.data_dir),
        "source": cfg.data_dir_source,
        "pending": pending,
        "moved_from": pointer.get("moved_from"),
        "drives": data_location.drives(),
    }


@router.post("/api/data-location")
def set_data_location(body: DataDirBody, request: Request) -> dict:
    cfg = request.app.state.cfg
    return data_location.choose(cfg.location_file, cfg.data_dir, cfg.data_dir_source, body.path, body.move)
