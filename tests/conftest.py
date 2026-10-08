from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

PORT = 8765


@pytest.fixture
def cfg(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        data_dir_source="default",
        location_file=tmp_path / "pointer" / "data-location.json",
        port=PORT,
        frontend_dist=tmp_path / "no-dist",
    )


@pytest.fixture(autouse=True)
def _no_real_model_folders(tmp_path: Path, monkeypatch):
    # My AI folders default to LM Studio's real models folder; tests must never write there.
    from app.services import myai

    monkeypatch.setattr(myai, "default_root", lambda data_dir: tmp_path / "myai-root")


@pytest.fixture
def client(cfg: Settings):
    with TestClient(create_app(cfg, PORT), base_url=f"http://127.0.0.1:{PORT}") as c:
        # Most tests count provider calls exactly; auto-titles add one. test_summaries turns it on.
        # Memory proposals add a note to every system prompt; test_memories turns it on.
        c.patch("/api/settings", json={"chat.auto_title": False, "memory.propose": False})
        yield c
