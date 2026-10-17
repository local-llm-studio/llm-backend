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


@pytest.fixture(autouse=True)
def _no_web_search_decision(monkeypatch):
    # Web search is on in every chat and the model decides per question: one more model call.
    # Most tests count provider calls exactly, so by default the decision is "no search";
    # test_web_search and test_research set their own.
    from app.services import web

    async def no_search(provider, model, question):
        return None

    monkeypatch.setattr(web, "make_query", no_search)


@pytest.fixture
def client(cfg: Settings):
    with TestClient(create_app(cfg, PORT), base_url=f"http://127.0.0.1:{PORT}") as c:
        # Most tests count provider calls exactly; auto-titles add one. test_summaries turns it on.
        # Memory proposals add a note to every system prompt; test_memories turns it on.
        # Web search adds a step before every reply; test_web_search and test_research turn it on.
        c.patch(
            "/api/settings",
            json={
                "chat.auto_title": False,
                "memory.propose": False,
                "chat.web_search": False,
                "chat.answer_style": "plain",
                # new chats answer at once and use no memories by default (Phase 13); most tests
                # were written for chats that think and remember (test_prompt_budget checks the default)
                "chat.think_first": True,
                "chat.use_memory": True,
            },
        )
        yield c
