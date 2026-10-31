"""Voice Studio: voices, consent and their folders."""

import json
from pathlib import Path

OWN = {
    "name": "My Lao voice",
    "languages": ["lo"],
    "consent": {"kind": "own", "speaker_name": "Tom", "confirmed": True},
}


def _create(client, body=None):
    r = client.post("/api/voices", json=body or OWN)
    assert r.status_code == 200, r.text
    return r.json()


def test_own_voice_needs_a_confirmation_and_gets_a_safe_folder(client, cfg):
    no = client.post("/api/voices", json={**OWN, "consent": {**OWN["consent"], "confirmed": False}}).json()
    assert no["error"]["code"] == "VOICE_CONSENT_MISSING"
    v = _create(client, {**OWN, "name": "ສຽງ ຂອງ ຂ້ອຍ/../x"})  # a name never becomes a path
    folder = Path(v["folder"])
    assert folder.parent == cfg.data_dir / "voices" and folder.name == v["id"] and len(v["id"]) == 12
    assert {p.name for p in folder.iterdir()} >= {
        "voice.json",
        "consent",
        "recordings",
        "scripts",
        "datasets",
        "models",
        "eval",
    }
    manifest = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "local-llm-studio.voice/1" and manifest["consent"]["kind"] == "own"
    assert (folder / "consent" / "consent.json").is_file()
    assert v["consent_ok"] and v["status"] == "draft" and v["takes"] == {"unreviewed": 0, "accepted": 0, "rejected": 0}


def test_another_persons_voice_needs_a_date_and_a_note_or_file(client):
    other = {"kind": "other", "speaker_name": "Noy", "date": "2026-10-10"}
    assert (
        client.post("/api/voices", json={**OWN, "consent": {**other, "date": "10/10/26"}}).json()["error"]["code"]
        == "VOICE_CONSENT_MISSING"
    )
    v = _create(client, {**OWN, "consent": other})
    assert not v["consent_ok"]  # no note and no file yet
    url = f"/api/voices/{v['id']}/consent-file"
    assert (
        client.post(url, params={"name": "../evil.pdf"}, content=b"x").json()["error"]["code"] == "VOICE_FILE_INVALID"
    )
    assert client.post(url, params={"name": "run.exe"}, content=b"x").json()["error"]["code"] == "VOICE_FILE_INVALID"
    ok = client.post(url, params={"name": "consent-noy.pdf"}, content=b"%PDF-1.4").json()
    assert ok["consent_ok"] and ok["consent"]["files"] == ["consent-noy.pdf"]
    assert (Path(v["folder"]) / "consent" / "consent-noy.pdf").read_bytes() == b"%PDF-1.4"
    assert client.post(url, params={"name": "consent-noy.pdf"}, content=b"y").status_code == 409  # never overwritten
    with_note = _create(client, {**OWN, "consent": {**other, "note": "Agreed in writing, kept by me."}})
    assert with_note["consent_ok"]
    # a consent file can be deleted again; without a note the voice then has no consent
    assert client.delete(f"{url}/other.pdf").status_code == 404
    gone = client.delete(f"{url}/consent-noy.pdf").json()
    assert gone["consent"]["files"] == [] and not gone["consent_ok"]
    assert not (Path(v["folder"]) / "consent" / "consent-noy.pdf").exists()


def test_rename_archive_and_ready_is_not_settable(client):
    v = _create(client)
    url = f"/api/voices/{v['id']}"
    r = client.patch(url, json={"name": "Renamed", "languages": ["lo", "th", "lo"], "status": "archived"}).json()
    assert r["name"] == "Renamed" and r["languages"] == ["lo", "th"] and r["status"] == "archived"
    assert client.patch(url, json={"status": "draft"}).json()["status"] == "draft"
    assert client.patch(url, json={"status": "ready"}).status_code == 422  # needs a listening test
    assert client.get("/api/voices").json()["items"][0]["name"] == "Renamed"


def test_delete_lists_the_files_then_removes_folder_and_rows(client):
    v = _create(client)
    folder = Path(v["folder"])
    (folder / "recordings" / "t1.wav").write_bytes(b"RIFF" + b"\0" * 96)
    preview = client.get(f"/api/voices/{v['id']}/delete-preview").json()
    paths = {f["path"] for f in preview["files"]}
    assert {"voice.json", "consent/consent.json", "recordings/t1.wav"} <= paths and preview["bytes"] > 100
    assert client.delete(f"/api/voices/{v['id']}").json() == {"deleted": v["id"]}
    assert not folder.exists() and client.get("/api/voices").json()["items"] == []
    assert client.delete(f"/api/voices/{v['id']}").status_code == 404


def test_a_folder_outside_the_voices_root_is_refused(client, tmp_path):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import Voice

    v = _create(client)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "keep.txt").write_text("x")
    with Session(get_engine()) as s:
        row = s.get(Voice, v["id"])
        row.folder_path = str(outside)
        s.add(row)
        s.commit()
    assert client.delete(f"/api/voices/{v['id']}").json()["error"]["code"] == "VOICE_FOLDER_INVALID"
    assert (outside / "keep.txt").exists()


def test_voice_folders_are_in_backups_only_when_asked(client, cfg):
    """A voice is a named person's recordings: a backup carries them to a new PC, but
    only when the user ticks it."""
    import zipfile

    _create(client)
    assert client.get("/api/settings").json()["values"]["backup.include_voices"] is False
    names = zipfile.ZipFile(client.post("/api/backup").json()["path"]).namelist()
    assert not any(n.startswith("voices/") for n in names)
    client.patch("/api/settings", json={"backup.include_voices": True})
    names = zipfile.ZipFile(client.post("/api/backup").json()["path"]).namelist()
    assert any(n.startswith("voices/") for n in names)


def test_a_voice_can_have_an_emoji(client):
    v = _create(client)
    assert v["icon"] == ""
    r = client.patch(f"/api/voices/{v['id']}", json={"icon": " 🎤 "})
    assert r.status_code == 200 and r.json()["icon"] == "🎤"
    assert client.patch(f"/api/voices/{v['id']}", json={"icon": ""}).json()["icon"] == ""
