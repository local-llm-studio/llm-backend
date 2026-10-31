"""One AI as one .zip, to move it to another PC."""

import io
import json
import zipfile
from pathlib import Path

import respx

from app.services import ai_package
from tests.test_myai import _create, _export


def _download(client, ai_id, training=False) -> bytes:
    r = client.get(f"/api/myai/{ai_id}/package?training={'true' if training else 'false'}")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    return r.content


@respx.mock
def test_an_ai_moves_to_another_pc_and_works_there(client):
    ai = _create(client, name="Rice helper")
    record = _export(ai)
    folder = Path(ai["folder"])
    (folder / "datasets").mkdir(exist_ok=True)
    (folder / "datasets" / "train.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
    (folder / "training" / "run-001").mkdir(parents=True)
    (folder / "training" / "run-001" / "adapter.bin").write_bytes(b"x" * 10)
    data = _download(client, ai["id"])
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "manifest.json" in names and f"files/{record['file']}" in names and "files/datasets/train.jsonl" in names
    assert not any(n.startswith("files/training/") for n in names) and "files/ai.json" not in names
    assert any(
        n.startswith("files/training/")
        for n in zipfile.ZipFile(io.BytesIO(_download(client, ai["id"], True))).namelist()
    )

    # "the other PC": Ollama lists the model, so the version is registered on import
    respx.get("http://localhost:1234/api/v1/models").respond(status_code=503)
    respx.get("http://localhost:11434/api/tags").respond(json={"models": [{"name": record["deploy"]["ollama"]}]})
    out = client.post("/api/myai/package", content=data).json()
    new = out["ai"]
    assert new["id"] != ai["id"] and new["folder"] != ai["folder"] and new["name"] == "Rice helper"
    assert out["registered"] == ["run-001"] and out["pending"] == [] and new["trained"] is True
    moved = json.loads((Path(new["folder"]) / "versions" / "run-001" / "version.json").read_text(encoding="utf-8"))
    assert moved["ai_id"] == new["id"] and moved["deploy"]["lmstudio_path"].startswith(
        f"my-ai/{Path(new['folder']).name}/"
    )
    assert (Path(new["folder"]) / "datasets" / "train.jsonl").is_file()


@respx.mock
def test_without_the_model_listed_the_ai_is_imported_and_waits(client):
    ai = _create(client)
    _export(ai)
    data = _download(client, ai["id"])
    respx.get("http://localhost:1234/api/v1/models").respond(status_code=503)
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    out = client.post("/api/myai/package", content=data).json()
    assert out["registered"] == [] and out["pending"] == [{"run": "run-001", "code": "AI_DEPLOY_MISSING"}]
    assert out["ai"]["status"] == "draft" and out["ai"]["agent_mode"] is False


def _zip(entries: dict[str, bytes], manifest: dict | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            "manifest.json",
            json.dumps(manifest or {"format": ai_package.FORMAT, "profile": {"name": "X", "method": "scratch"}}),
        )
        for name, data in entries.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_a_bad_package_is_refused_and_leaves_nothing(client):
    before = len(client.get("/api/myai").json()["items"])
    cases = [
        (b"not a zip", "not_zip"),
        (_zip({}, {"format": "other"}), "manifest"),
        (_zip({"files/../evil.txt": b"x"}), "package_path"),
        (_zip({"other/file.txt": b"x"}), "package_path"),
        (_zip({"files/C:/x.txt": b"x"}), "package_path"),
        (_zip({}, {"format": ai_package.FORMAT, "profile": {"name": "", "method": "nope"}}), "profile"),
    ]
    for data, reason in cases:
        r = client.post("/api/myai/package", content=data)
        assert r.status_code == 400 and r.json()["error"]["params"]["reason"] == reason, reason
    assert len(client.get("/api/myai").json()["items"]) == before


def test_a_zip_bomb_is_refused():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", "{}")
        z.writestr("files/big.txt", b"0" * 10_000_000)
    z = zipfile.ZipFile(io.BytesIO(buf.getvalue()))
    try:
        ai_package.check_entries(z, 10**12)
    except Exception as e:  # noqa: BLE001
        assert e.params["reason"] == "ratio"  # type: ignore[attr-defined]
    else:
        raise AssertionError("expected a refusal")


def test_undo_copies_of_the_data_stay_on_this_pc(tmp_path):
    from app.services.ai_package import package_files

    (tmp_path / "datasets/source").mkdir(parents=True)
    (tmp_path / "datasets/source/manual.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "datasets/backups/20261031-120000-000000-dedupe").mkdir(parents=True)
    (tmp_path / "datasets/backups/20261031-120000-000000-dedupe/manual.jsonl").write_text("{}\n", encoding="utf-8")
    names = [name for _, name in package_files(tmp_path, training=False)]
    assert any(n.endswith("datasets/source/manual.jsonl") for n in names)
    assert not any("backups" in n for n in names)
