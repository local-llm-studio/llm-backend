"""Backup and restore (Phase 7 item 31)."""

import io
import json
import sqlite3
import zipfile
from datetime import UTC, datetime, timedelta

from alembic.script import ScriptDirectory

from app.db import alembic_config
from app.routers import backup as backup_router


def head(cfg) -> str:
    return ScriptDirectory.from_config(alembic_config(cfg.db_path)).get_current_head()


def make_chat(client, title):
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"title": title})
    return chat["id"]


def test_backup_then_restore_brings_data_back(client, cfg):
    make_chat(client, "keep me")
    (cfg.chat_logs_dir / "note.txt").write_text("log", encoding="utf-8")
    client.put("/api/agent/settings", json={"max_steps": 4})  # agent settings travel too
    made = client.post("/api/backup").json()
    m = made["manifest"]
    assert m["format"] == "local-llm-studio-backup" and m["revision"] == head(cfg) and m["counts"]["chats"] == 1
    assert m["includes"] == ["chat_logs"]
    with zipfile.ZipFile(made["path"]) as z:
        assert {"manifest.json", "app.db", "chat_logs/note.txt"} <= set(z.namelist())

    # Change things after the backup.
    make_chat(client, "added later")
    client.put("/api/agent/settings", json={"max_steps": 12})
    (cfg.chat_logs_dir / "note.txt").write_text("changed", encoding="utf-8")

    listed = client.get("/api/backup").json()
    assert listed["folder"] == str(cfg.backups_dir) and listed["backups"][0]["name"] == made["name"]
    check = client.get(f"/api/backup/check/{made['name']}").json()
    assert check["manifest"]["counts"]["chats"] == 1

    r = client.post("/api/backup/restore", json={"name": made["name"]}).json()
    assert r["replaced"] == ["chat_logs"] and r["before"]["name"].endswith("-before-restore.zip")
    assert [c["title"] for c in client.get("/api/chats").json()] == ["keep me"]
    assert client.get("/api/agent").json()["settings"]["max_steps"] == 4
    assert (cfg.chat_logs_dir / "note.txt").read_text(encoding="utf-8") == "log"
    # The data from before the restore was saved and can be restored in turn.
    r = client.post("/api/backup/restore", json={"name": r["before"]["name"]}).json()
    assert {c["title"] for c in client.get("/api/chats").json()} == {"keep me", "added later"}


def test_download_only_backup_files(client):
    made = client.post("/api/backup").json()
    r = client.get(f"/api/backup/file/{made['name']}")
    assert r.status_code == 200 and r.content[:2] == b"PK"
    for bad in ("..%5Capp.db", "app.db", "local-llm-studio-backup-x.zip"):
        assert client.get(f"/api/backup/file/{bad}").status_code == 404


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_upload_checks_and_refuses_bad_backups(client, cfg, tmp_path):
    made = client.post("/api/backup").json()
    good = open(made["path"], "rb").read()
    r = client.post("/api/backup/upload", content=good).json()
    assert r["name"] == "incoming-restore.zip" and r["manifest"]["counts"]["chats"] == 0

    def code(body: bytes) -> tuple[str, str | None]:
        e = client.post("/api/backup/upload", content=body).json()["error"]
        return e["code"], e["params"].get("reason")

    assert code(b"not a zip") == ("BACKUP_INVALID", "not_zip")
    manifest = json.loads(zipfile.ZipFile(made["path"]).read("manifest.json"))
    db = zipfile.ZipFile(made["path"]).read("app.db")
    assert code(_zip({"manifest.json": json.dumps(manifest).encode(), "app.db": db, "../evil.txt": b"x"})) == (
        "BACKUP_INVALID",
        "unsafe_name",
    )
    assert (
        code(_zip({"manifest.json": json.dumps(manifest).encode(), "app.db": db, "models/x.bin": b"x"}))[1]
        == "unsafe_name"
    )
    assert code(_zip({"app.db": db}))[1] == "no_manifest"
    assert (
        code(_zip({"manifest.json": json.dumps(manifest).encode(), "app.db": b"garbage" * 100}))[0] == "BACKUP_DAMAGED"
    )
    # A backup from a newer app: its schema revision is unknown here.
    newer = tmp_path / "newer.db"
    newer.write_bytes(db)
    con = sqlite3.connect(newer)
    con.execute("UPDATE alembic_version SET version_num = '0099'")
    con.commit()
    con.close()
    e = client.post(
        "/api/backup/upload",
        content=_zip({"manifest.json": json.dumps(manifest).encode(), "app.db": newer.read_bytes()}),
    ).json()["error"]
    assert e["code"] == "BACKUP_TOO_NEW"


def test_settings_and_schedule(client, cfg, tmp_path):
    assert (
        client.patch("/api/settings", json={"backup.folder": "relative"}).json()["error"]["code"] == "INVALID_SETTING"
    )
    assert client.patch("/api/settings", json={"backup.keep": 5}).json()["error"]["code"] == "INVALID_SETTING"
    folder = tmp_path / "bk"
    folder.mkdir()
    client.patch("/api/settings", json={"backup.folder": str(folder), "backup.schedule": "daily", "backup.keep": 3})
    app = client.app
    start = datetime(2026, 10, 1, tzinfo=UTC)
    made = []
    for day in range(5):
        # Two checks a day: only the first one makes a backup.
        for hours in (0, 6):
            now = start + timedelta(days=day, hours=hours)
            if r := backup_router.run_schedule_once(app, now):
                made.append(r["name"])
    assert len(made) == 5 and len(set(made)) == 5
    assert len(list(folder.glob("*-scheduled.zip"))) == 3  # keeps the newest 3
    backup_router.run_schedule_once(app, start + timedelta(days=9))
    assert len(list(folder.glob("*-scheduled.zip"))) == 3  # keeps the newest 3
    client.patch("/api/settings", json={"backup.schedule": "off"})
    assert backup_router.run_schedule_once(app, start + timedelta(days=30)) is None


# --- Phase 17 item 133: moving to another PC ---------------------------------------------------


def _ai(client, cfg, tmp_path):
    from tests.test_training_jobs import _ai_with_data

    ai = _ai_with_data(client)
    folder = __import__("pathlib").Path(ai["folder"])
    (folder / "training" / "run-001" / "checkpoints" / "checkpoint-25").mkdir(parents=True)
    (folder / "training" / "run-001" / "checkpoints" / "checkpoint-25" / "w.bin").write_bytes(b"big")
    (folder / "training" / "run-001" / "adapter").mkdir()
    (folder / "training" / "run-001" / "adapter" / "adapter_model.safetensors").write_bytes(b"lora")
    cfg_json = {"ai_folder": str(folder), "run": "run-001"}
    (folder / "training" / "run-001" / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
    (folder / "lao-run-001-Q4_K_M.gguf").write_bytes(b"gguf")
    return ai, folder


def test_ai_folders_voices_and_images_go_into_a_move_backup(client, cfg, tmp_path):
    ai, folder = _ai(client, cfg, tmp_path)
    (cfg.data_dir / "voices" / "v1").mkdir(parents=True)
    (cfg.data_dir / "voices" / "v1" / "take.wav").write_bytes(b"RIFF")
    client.patch("/api/settings", json={"backup.include_myai": True, "backup.include_voices": True})
    made = client.post("/api/backup").json()
    names = set(zipfile.ZipFile(made["path"]).namelist())
    d = folder.name
    assert f"myai/{d}/training/run-001/adapter/adapter_model.safetensors" in names
    assert "voices/v1/take.wav" in names
    assert not any("checkpoints" in n for n in names)  # only for resuming a stopped run
    assert f"myai/{d}/lao-run-001-Q4_K_M.gguf" not in names  # model files only when asked
    entry = {"id": ai["id"], "name": "Lao", "folder": str(folder), "dir": d, "models": False}
    assert made["manifest"]["myai"] == [entry]
    client.patch("/api/settings", json={"backup.include_myai_models": True})
    names = set(zipfile.ZipFile(client.post("/api/backup").json()["path"]).namelist())
    assert f"myai/{d}/lao-run-001-Q4_K_M.gguf" in names


def test_restoring_on_another_pc_puts_the_ai_folder_where_it_can_go(client, cfg, tmp_path, monkeypatch):
    from app.services import backup as service

    ai, folder = _ai(client, cfg, tmp_path)
    client.patch("/api/settings", json={"backup.include_myai": True})
    made = client.post("/api/backup").json()
    # the other PC has no drive like the old path: the folder goes under this PC's My AI folder
    here = tmp_path / "new-pc-ais"
    monkeypatch.setattr(service, "ai_target", lambda original, dir_name, fallback: here / dir_name)
    (here / folder.name).mkdir(parents=True)
    (here / folder.name / "old.txt").write_text("mine", encoding="utf-8")  # already there: kept aside
    r = client.post("/api/backup/restore", json={"name": made["name"]}).json()
    moved = r["ais"][0]
    assert moved["to"] == str(here / folder.name) and moved["moved_aside"]
    assert (here / folder.name / "training" / "run-001" / "adapter" / "adapter_model.safetensors").is_file()
    assert (__import__("pathlib").Path(moved["moved_aside"]) / "old.txt").read_text(encoding="utf-8") == "mine"
    cfg_json = json.loads((here / folder.name / "training" / "run-001" / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["ai_folder"] == str(here / folder.name)
    assert client.get(f"/api/myai/{ai['id']}").json()["folder"] == str(here / folder.name)
    assert isinstance(r["missing_paths"], list)


def test_ai_target_keeps_the_old_path_when_its_drive_exists(tmp_path):
    from app.services import backup as service

    assert service.ai_target(str(tmp_path / "x" / "lao-1"), "lao-1", tmp_path / "fb") == tmp_path / "x" / "lao-1"
    assert service.ai_target("Q:\\nowhere\\lao-1", "lao-1", tmp_path / "fb") == tmp_path / "fb" / "lao-1"
    assert service.missing_paths({"backup.folder": str(tmp_path / "gone"), "myai.folder": ""}) == [
        {"key": "backup.folder", "path": str(tmp_path / "gone")}
    ]
