"""App configuration from environment variables and an optional .env file.

All user data lives under DATA_DIR. No other paths are hard-coded.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")


def _default_data_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) if appdata else Path.home() / ".local" / "share"
    return base / "LocalLLMStudio"


def _split(value: str) -> list[str]:
    return [x.strip().lower() for x in value.split(",") if x.strip()]


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("DATA_DIR") or _default_data_dir()))
    port: int = int(os.environ.get("PORT", "8765"))
    # Extra provider hosts allowed besides localhost (comma separated). Empty by default.
    host_allowlist: list[str] = field(default_factory=lambda: _split(os.environ.get("HOST_ALLOWLIST", "")))
    # Vite dev server origin, allowed only when set (development).
    dev_origin: str = os.environ.get("DEV_ORIGIN", "")
    frontend_dist: Path = field(
        default_factory=lambda: Path(os.environ.get("FRONTEND_DIST") or BACKEND_DIR.parent / "llm-frontend" / "dist")
    )
    whisper_model: str = os.environ.get("WHISPER_MODEL", "large-v3")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def chat_logs_dir(self) -> Path:
        return self.data_dir / "chat_logs"

    @property
    def backups_dir(self) -> Path:
        return self.data_dir / "backups"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.chat_logs_dir, self.backups_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
