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


@pytest.fixture
def client(cfg: Settings):
    with TestClient(create_app(cfg, PORT), base_url=f"http://127.0.0.1:{PORT}") as c:
        yield c
