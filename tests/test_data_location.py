"""Choosing and moving the data folder (DATA_DIR)."""

import types

import pytest

from app import data_location as dl
from app.errors import AppError


def test_resolve_order(tmp_path, monkeypatch):
    pointer = tmp_path / "ptr.json"
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    assert dl.resolve(pointer) == (tmp_path / "appdata" / "LocalLLMStudio", "default")
    dl.write_pointer(pointer, {"data_dir": str(tmp_path / "E" / "LLM")})
    assert dl.resolve(pointer) == (tmp_path / "E" / "LLM", "settings")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "env"))
    assert dl.resolve(pointer) == (tmp_path / "env", "env")


def make_data(path):
    (path / "chat_logs").mkdir(parents=True)
    (path / "app.db").write_bytes(b"db")
    (path / "chat_logs" / "a.json").write_text("{}")
    (path / "app.lock").write_text("")
    (path / "runtime.json").write_text("{}")


def test_choose_then_move_at_next_start(tmp_path):
    pointer, old, new = tmp_path / "ptr.json", tmp_path / "C" / "data", tmp_path / "E" / "LocalLLMStudio"
    make_data(old)
    out = dl.choose(pointer, old, "default", str(new), move=True)
    assert out == {"pending": str(new.resolve()), "move": True, "uses_existing_data": False}
    assert not (new / "app.db").exists()  # nothing is copied while the app runs

    assert dl.apply_pending_move(pointer, new.resolve()) == str(old.resolve())
    assert (new / "app.db").read_bytes() == b"db" and (new / "chat_logs" / "a.json").exists()
    assert not (new / "app.lock").exists() and not (new / "runtime.json").exists()
    assert (old / "app.db").exists()  # the old folder is kept
    assert dl.apply_pending_move(pointer, new.resolve()) is None  # done once
    assert dl.read_pointer(pointer)["moved_from"] == str(old.resolve())


def test_choose_folder_that_already_has_data(tmp_path):
    pointer, old, new = tmp_path / "ptr.json", tmp_path / "C" / "data", tmp_path / "E" / "data"
    make_data(old)
    make_data(new)
    assert dl.choose(pointer, old, "default", str(new), move=True)["uses_existing_data"] is True
    assert "move_from" not in dl.read_pointer(pointer)


@pytest.mark.parametrize(
    ("path", "code"),
    [("relative\\folder", "DATA_DIR_INVALID"), ("SAME", "DATA_DIR_SAME"), ("INSIDE", "DATA_DIR_NESTED")],
)
def test_choose_rejects_bad_paths(tmp_path, path, code):
    old = tmp_path / "data"
    make_data(old)
    path = {"SAME": str(old), "INSIDE": str(old / "sub")}.get(path, path)
    with pytest.raises(AppError) as e:
        dl.choose(tmp_path / "ptr.json", old, "default", path, move=True)
    assert e.value.code == code


def test_env_wins_and_cannot_be_changed_from_ui(tmp_path):
    with pytest.raises(AppError) as e:
        dl.choose(tmp_path / "p.json", tmp_path / "d", "env", str(tmp_path / "x"), move=True)
    assert e.value.code == "DATA_DIR_FROM_ENV"


def test_not_enough_space(tmp_path, monkeypatch):
    old = tmp_path / "data"
    make_data(old)
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=10, total=100, used=90))
    with pytest.raises(AppError) as e:
        dl.choose(tmp_path / "p.json", old, "default", str(tmp_path / "E"), move=True)
    assert e.value.code == "DISK_SPACE_LOW"


def test_routes(client, cfg, tmp_path):
    info = client.get("/api/data-location").json()
    assert info["current"] == str(cfg.data_dir) and info["source"] == "default" and info["pending"] is None
    assert info["drives"] and {"drive", "free_bytes", "total_bytes"} <= set(info["drives"][0])
    target = tmp_path / "Edrive" / "LocalLLMStudio"
    r = client.post("/api/data-location", json={"path": str(target), "move": True})
    assert r.json()["move"] is True
    assert client.get("/api/data-location").json()["pending"] == str(target.resolve())
