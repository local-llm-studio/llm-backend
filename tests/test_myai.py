import json
from pathlib import Path

import pytest
import respx
from sqlmodel import Session

from app.agent import admin
from app.db import get_engine
from app.errors import AppError
from app.models import AIVersion
from app.services import myai as service

FINETUNE = {
    "name": "Lao helper",
    "method": "finetune",
    "base_provider": "ollama",
    "base_model": "qwen3:4b",
    "system_prompt": "Answer in Lao.",
    "params": {"temperature": 0.3},
    "use_knowledge": True,
}


@pytest.fixture(autouse=True)
def _not_admin(monkeypatch):
    monkeypatch.setattr(admin, "is_elevated", lambda: False)


def _train(ai_id, model="lao-helper:v1"):
    """What training adds: a trained version and where it is deployed."""
    with Session(get_engine()) as s:
        top = max(v.version for v in service.versions(s, ai_id))
        config = {"deploy_provider": "ollama", "deploy_model": model}
        s.add(AIVersion(ai_id=ai_id, version=top + 1, kind="adapter", config_json=json.dumps(config), sha256="x"))
        s.commit()


def _create(client, **over):
    r = client.post("/api/myai", json={**FINETUNE, **over})
    assert r.status_code == 200, r.text
    return r.json()


def test_create_makes_a_folder_a_manifest_and_version_1(client, tmp_path):
    ai = _create(client, name="ຜູ້ຊ່ວຍ ລາວ")  # a Lao name never becomes a path
    folder = Path(ai["folder"])
    assert folder.parent == tmp_path / "myai-root"
    assert ai["slug"].startswith("ai-") and folder.name == ai["slug"]
    assert {p.name for p in folder.iterdir()} >= {"ai.json", "datasets", "training", "versions"}
    manifest = json.loads((folder / "ai.json").read_text(encoding="utf-8"))
    assert manifest["id"] == ai["id"] and manifest["name"] == "ຜູ້ຊ່ວຍ ລາວ" and manifest["versions"][0]["version"] == 1
    # not trained yet: it cannot answer (the base model never answers in its place)
    assert ai["version"] == 1 and ai["unusable_reason"] == "AI_NOT_TRAINED" and ai["trained"] is False
    assert client.get("/api/myai").json()["items"][0]["id"] == ai["id"]


def test_method_rules(client):
    def code(**over):
        return client.post("/api/myai", json={**FINETUNE, **over}).json()["error"]

    assert code(base_model="")["params"] == {"field": "base_model"}
    assert code(method="distill")["params"] == {"field": "teacher_model"}
    assert code(method="distill", teacher_provider="myai", teacher_model="nope")["params"] == {"field": "teacher_model"}
    teacher = _create(client, name="Teacher")
    student = _create(client, method="distill", teacher_provider="myai", teacher_model=teacher["id"])
    assert student["teacher_model"] == teacher["id"]
    # from scratch needs no base model, but cannot chat until it is trained
    scratch = _create(client, method="scratch", base_provider=None, base_model=None)
    assert scratch["unusable_reason"] == "AI_NOT_TRAINED"


def test_untrained_ai_never_answers_with_its_base_model(client):
    ai = _create(client)
    chat = client.post("/api/chats").json()["id"]
    r = client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "AI_NOT_TRAINED"
    _train(ai["id"])
    used = client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]}).json()
    assert (used["provider"], used["model"]) == ("ollama", "lao-helper:v1")  # its own trained model
    # a chat whose AI version is not a trained one gets no reply
    with Session(get_engine()) as s:
        config_version = service.versions(s, ai["id"])[0].id
    from app.models import Chat

    with Session(get_engine()) as s:
        row = s.get(Chat, chat)
        row.ai_version_id = config_version
        s.add(row)
        s.commit()
    r = client.post(f"/api/chats/{chat}/messages", json={"content": "hi"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "AI_NOT_TRAINED"
    assert client.get(f"/api/chats/{chat}").json()["messages"] == []  # the question was not saved either


def test_edit_is_a_new_version_and_old_chats_keep_theirs(client):
    ai = _create(client)
    _train(ai["id"])
    chat = client.post("/api/chats").json()
    used = client.patch(f"/api/chats/{chat['id']}", json={"ai_id": ai["id"]}).json()
    assert (used["provider"], used["model"], used["system_prompt"]) == ("ollama", "lao-helper:v1", "Answer in Lao.")
    assert used["params"] == {"temperature": 0.3} and used["use_knowledge"] is True
    v1 = used["ai_version_id"]

    edited = client.put(f"/api/myai/{ai['id']}", json={**FINETUNE, "system_prompt": "Answer in Thai."}).json()
    assert edited["version"] == 3 and [v["version"] for v in edited["versions"]] == [1, 2, 3]
    assert edited["unusable_reason"] is None  # editing settings keeps the trained model usable
    old = client.get(f"/api/chats/{chat['id']}").json()
    assert old["system_prompt"] == "Answer in Lao." and old["ai_version_id"] == v1
    new = client.post("/api/chats").json()["id"]
    assert client.patch(f"/api/chats/{new}", json={"ai_id": ai["id"]}).json()["system_prompt"] == "Answer in Thai."
    # the method is fixed once created
    r = client.put(f"/api/myai/{ai['id']}", json={**FINETUNE, "method": "scratch"})
    assert r.json()["error"]["params"] == {"field": "method"}


def test_chat_settings_are_locked_while_the_ai_is_set(client):
    ai = _create(client)
    _train(ai["id"])
    chat = client.post("/api/chats").json()["id"]
    client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]})
    for change in ({"system_prompt": "x"}, {"model": "other"}, {"params": {"temperature": 1}}, {"use_memory": False}):
        assert client.patch(f"/api/chats/{chat}", json=change).json()["error"]["code"] == "AI_LOCKED"
    assert client.patch(f"/api/chats/{chat}", json={"title": "ok"}).status_code == 200
    assert client.patch(f"/api/chats/{chat}", json={"agent_mode": False}).status_code == 200  # off is always allowed
    # the bar's Think button: only "think" changes, the AI's own settings stay
    think = client.patch(f"/api/chats/{chat}", json={"params": {"temperature": 0.3, "think": "off"}}).json()
    assert think["params"] == {"temperature": 0.3, "think": "off"}
    sneaky = {"params": {"temperature": 1.5, "think": "on"}}  # Think plus another setting: still locked
    assert client.patch(f"/api/chats/{chat}", json=sneaky).json()["error"]["code"] == "AI_LOCKED"
    # back to a plain chat: settings stay, the lock goes
    plain = client.patch(f"/api/chats/{chat}", json={"ai_id": None, "provider": "lmstudio"}).json()
    assert plain["ai_id"] is None and plain["provider"] == "lmstudio" and plain["system_prompt"] == "Answer in Lao."


def test_unusable_ais_are_refused_in_chat(client):
    chat = client.post("/api/chats").json()["id"]
    scratch = _create(client, method="scratch", base_provider=None, base_model=None)
    assert client.patch(f"/api/chats/{chat}", json={"ai_id": scratch["id"]}).json()["error"]["code"] == "AI_NOT_TRAINED"
    ai = _create(client)
    _train(ai["id"])
    client.post(f"/api/myai/{ai['id']}/status", json={"status": "archived"})
    assert client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]}).json()["error"]["code"] == "AI_ARCHIVED"
    assert client.patch(f"/api/chats/{chat}", json={"ai_id": "nope"}).status_code == 404


def test_a_profile_cannot_raise_agent_permissions(client):
    # Agent mode is off in Settings: a profile cannot ask for it
    r = client.post("/api/myai", json={**FINETUNE, "agent_mode": True})
    assert r.status_code == 403 and r.json()["error"]["code"] == "PROFILE_PERMISSION_EXCEEDED"
    # allowed while the master switch is on, but a chat still gets it only while it is allowed
    client.put("/api/agent/settings", json={"enabled": True, "roots": []})
    ai = _create(client, agent_mode=True)
    _train(ai["id"])
    client.put("/api/agent/settings", json={"enabled": False, "roots": []})
    chat = client.post("/api/chats").json()["id"]
    assert client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]}).json()["agent_mode"] is False


def test_import_is_untrusted_and_export_has_no_paths(client):
    client.put("/api/agent/settings", json={"enabled": True, "roots": []})
    _create(client, agent_mode=True)
    exported = client.get("/api/myai/export").json()
    assert "folder" not in exported["ais"][0] and "id" not in exported["ais"][0]
    bad = {**exported["ais"][0], "folder": "C:/Windows", "method": "nope"}
    r = client.post("/api/myai/import", json={"format": exported["format"], "ais": [exported["ais"][0], bad]}).json()
    assert r == {"imported": 1, "skipped": 1}
    newest = client.get("/api/myai").json()["items"][0]
    assert newest["agent_mode"] is False and newest["status"] == "draft"
    assert (
        client.post("/api/myai/import", json={"format": "other", "ais": []}).json()["error"]["code"]
        == "PROFILE_INVALID"
    )


@respx.mock
def test_delete_keeps_chats_and_only_removes_its_own_folder(client):
    # its model is loaded in LM Studio: it is unloaded before the folder goes
    loaded = {"type": "llm", "publisher": "my-ai", "key": "", "loaded_instances": [{"id": "inst-1"}]}
    respx.get("http://localhost:1234/api/v1/models").mock(
        side_effect=lambda req: __import__("httpx").Response(200, json={"models": [loaded]})
    )
    unload = respx.post("http://localhost:1234/api/v1/models/unload").respond(json={})
    ai = _create(client)
    loaded["key"] = ai["slug"]
    _train(ai["id"])
    chat = client.post("/api/chats").json()["id"]
    client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]})
    preview = client.get(f"/api/myai/{ai['id']}/delete-preview").json()
    assert preview["chats"] == 1 and preview["files"] == 1 and preview["exists"]
    # a folder whose ai.json names another AI is never deleted
    folder = Path(ai["folder"])
    (folder / "ai.json").write_text(json.dumps({"id": "someone-else"}), encoding="utf-8")
    assert client.delete(f"/api/myai/{ai['id']}?delete_files=true").json()["error"]["code"] == "MYAI_FOLDER_NOT_OWNED"
    (folder / "ai.json").write_text(json.dumps({"id": ai["id"]}), encoding="utf-8")
    assert client.delete(f"/api/myai/{ai['id']}?delete_files=true").json() == {
        "deleted": ai["id"],
        "files_deleted": True,
    }
    assert not folder.exists() and unload.called
    kept = client.get(f"/api/chats/{chat}").json()
    assert kept["ai_id"] is None and kept["system_prompt"] == "Answer in Lao."
    assert kept["model"] is None  # its trained model was deleted with the folder


def test_paths_cannot_leave_the_ai_folder(tmp_path):
    root = tmp_path / "root"
    with pytest.raises(AppError) as e:
        service.create_folder(root, "../escape")
    assert e.value.code == "PROFILE_INVALID"
    folder = service.create_folder(root, "ok-1234")
    profile = type("P", (), {"folder": str(folder)})()
    assert service.file_in(profile, "datasets/train.jsonl").parent.name == "datasets"
    for bad in ("../other/ai.json", "..\\..\\x", "C:/Windows/x"):
        with pytest.raises(AppError) as e:
            service.file_in(profile, bad)
        assert e.value.code == "MYAI_PATH_OUTSIDE"


def test_folder_setting_must_be_an_existing_absolute_folder(client, tmp_path):
    assert (
        client.patch("/api/settings", json={"myai.folder": "relative/x"}).json()["error"]["code"] == "INVALID_SETTING"
    )
    target = tmp_path / "E-drive"
    target.mkdir()
    assert client.patch("/api/settings", json={"myai.folder": str(target)}).status_code == 200
    ai = _create(client)
    assert Path(ai["folder"]).parent == target
    assert client.get("/api/myai").json()["root"] == str(target)


def _export(ai, run="run-001", content=b"GGUF fake model", **over):
    """What training/export.py leaves in the AI's folder."""
    import hashlib

    folder = Path(ai["folder"])
    gguf = folder / f"{ai['slug']}-{run}-Q4_K_M.gguf"
    gguf.write_bytes(content)
    record = {
        "format": "local-llm-studio.ai-version/1",
        "ai_id": ai["id"],
        "run": run,
        "kind": "merged",
        "file": gguf.name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "quantization": "q4_k_m",
        "base_model": "unsloth/Qwen2.5-0.5B-Instruct",
        "dataset_card": {"counts": {"train": 30}},
        "deploy": {"ollama": f"my-ai-{ai['slug']}:{run}"},
        **over,
    }
    (folder / "versions" / run).mkdir(parents=True, exist_ok=True)
    (folder / "versions" / run / "version.json").write_text(json.dumps(record), encoding="utf-8")
    return record


@respx.mock
def test_register_an_exported_run_makes_the_ai_usable(client):
    ai = _create(client)
    record = _export(ai)
    assert client.get(f"/api/myai/{ai['id']}/exports").json()[0]["registered"] is False
    respx.get("http://localhost:1234/api/v1/models").respond(status_code=503)  # LM Studio not running
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    r = client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"})
    assert r.json()["error"] == {
        "code": "AI_DEPLOY_MISSING",
        "params": {"model": f"my-ai/{ai['slug']}/{record['file']}"},
    }
    respx.get("http://localhost:11434/api/tags").respond(json={"models": [{"name": record["deploy"]["ollama"]}]})
    done = client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"}).json()
    assert done["trained"] is True and done["unusable_reason"] is None and done["versions"][-1]["kind"] == "merged"
    assert client.get(f"/api/myai/{ai['id']}/exports").json()[0]["registered"] is True
    chat = client.post("/api/chats").json()["id"]
    used = client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]}).json()
    assert (used["provider"], used["model"]) == ("ollama", record["deploy"]["ollama"])


def test_register_refuses_a_changed_file_or_someone_elses_record(client):
    ai = _create(client)
    _export(ai, sha256="0" * 64)
    assert (
        client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"}).json()["error"]["code"]
        == "MYAI_HASH_MISMATCH"
    )
    _export(ai, run="run-002", ai_id="other")
    assert (
        client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-002"}).json()["error"]["code"]
        == "MYAI_VERSION_INVALID"
    )
    _export(ai, run="run-003", file="../../outside.gguf")
    assert (
        client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-003"}).json()["error"]["code"]
        == "MYAI_PATH_OUTSIDE"
    )
    assert client.post(f"/api/myai/{ai['id']}/register", json={"run": "../x"}).status_code == 422


@respx.mock
def test_register_finds_the_file_in_lm_studio(client):
    ai = _create(client)
    record = _export(ai)
    other = {"type": "llm", "publisher": "Qwen", "key": "qwen3-4b", "size_bytes": record["bytes"]}
    ours = {"type": "llm", "publisher": "my-ai", "key": ai["slug"], "size_bytes": record["bytes"]}
    respx.get("http://localhost:1234/api/v1/models").respond(json={"models": [other]})
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    assert (
        client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"}).json()["error"]["code"]
        == "AI_DEPLOY_MISSING"
    )
    respx.get("http://localhost:1234/api/v1/models").respond(json={"models": [other, ours]})
    done = client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"}).json()
    assert done["trained"] is True
    chat = client.post("/api/chats").json()["id"]
    used = client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]}).json()
    assert (used["provider"], used["model"]) == ("lmstudio", ai["slug"])


def test_lm_studio_match_needs_one_clear_candidate():
    from app.routers.myai import match_lmstudio

    rec = {"file": "lao-a1-run-001-Q4_K_M.gguf", "bytes": 10}
    two_sizes = [
        {"publisher": "my-ai", "key": "lao-a1", "size_bytes": 10},
        {"publisher": "my-ai", "key": "other-b2", "size_bytes": 10},
    ]
    assert match_lmstudio(two_sizes, rec, "lao-a1") == "lao-a1"  # same size twice: the name decides
    assert match_lmstudio([{"publisher": "Qwen", "key": "x", "size_bytes": 10}], rec, "lao-a1") is None


def test_training_data_from_compare_and_review(client):
    ai = _create(client)
    good = {
        "messages": [{"role": "user", "content": "ສະບາຍດີ"}, {"role": "assistant", "content": "ສະບາຍດີ!"}],
        "source_kind": "compare",
        "source_model": "qwen3-4b",
    }
    summary = client.post(f"/api/myai/{ai['id']}/dataset/records", json=good).json()
    assert summary["files"] == [
        {"name": "collected.jsonl", "records": 1, "bytes": summary["files"][0]["bytes"], "weight": 1}
    ]
    line = json.loads((Path(ai["folder"]) / "datasets/source/collected.jsonl").read_text(encoding="utf-8"))
    assert line["meta"]["source_model"] == "qwen3-4b" and line["messages"][1]["content"] == "ສະບາຍດີ!"
    no_answer = {"messages": [{"role": "user", "content": "q"}, {"role": "user", "content": "q2"}]}
    assert (
        client.post(f"/api/myai/{ai['id']}/dataset/records", json=no_answer).json()["error"]["code"]
        == "DATASET_INVALID"
    )
    # Review answers: corrected answers become review.jsonl (replaced, not appended)
    client.post("/api/corrections", json={"question": "2+2?", "corrected_answer": "4"})
    for _ in range(2):
        summary = client.post(f"/api/myai/{ai['id']}/dataset/from-review", json={"sources": ["corrections"]}).json()
    review = next(f for f in summary["files"] if f["name"] == "review.jsonl")
    assert review["records"] == 1 and summary["records"] == 2
    assert client.delete(f"/api/myai/{ai['id']}/dataset/files/review.jsonl").json()["records"] == 1
    assert client.delete(f"/api/myai/{ai['id']}/dataset/files/..%5Cai.json").status_code in (400, 404)


def test_eval_set_is_linked_and_written_for_exclusion(client):
    from sqlmodel import Session as S

    from app.db import get_engine
    from app.models import AIProfile

    eval_set = client.post(
        "/api/evals/sets", json={"name": "Lao", "items": [{"prompt": "ລາວ?", "reference": "ແມ່ນ"}]}
    ).json()
    assert (
        client.post("/api/myai", json={**FINETUNE, "eval_set_id": "nope"}).json()["error"]["code"]
        == "EVAL_SET_NOT_FOUND"
    )
    ai = _create(client, eval_set_id=eval_set["id"])
    assert ai["eval_set_id"] == eval_set["id"]
    with S(get_engine()) as s:
        path = service.write_eval_exclude(s, s.get(AIProfile, ai["id"]))
    assert json.loads(path.read_text(encoding="utf-8")) == {"prompt": "ລາວ?", "reference": "ແມ່ນ"}


@respx.mock
def test_delete_a_run_removes_its_files_and_moves_chats(client):
    ai = _create(client)
    folder = Path(ai["folder"])

    def lmstudio(_req):
        import httpx

        files = sorted(folder.glob("*.gguf"))
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "type": "llm",
                        "publisher": "my-ai",
                        "key": f.stem,
                        "size_bytes": f.stat().st_size,
                        "loaded_instances": [],
                    }
                    for f in files
                ]
            },
        )

    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lmstudio)
    for run, content in (("run-001", b"GGUF one"), ("run-002", b"GGUF two!")):
        _export(ai, run=run, content=content)
        (folder / "training" / run / "checkpoints").mkdir(parents=True)
        (folder / "training" / run / "checkpoints" / "x.bin").write_bytes(b"0" * 100)
        assert client.post(f"/api/myai/{ai['id']}/register", json={"run": run}).json()["trained"] is True
    chat = client.post("/api/chats").json()["id"]
    used = client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]}).json()  # the newest: run-002
    assert used["model"].endswith("run-002-Q4_K_M")

    preview = client.get(f"/api/myai/{ai['id']}/runs/run-002/delete-preview").json()
    assert preview["chats"] == 1 and preview["registered"] and preview["bytes"] > 100
    done = client.delete(f"/api/myai/{ai['id']}/runs/run-002").json()
    assert done["chats_moved"] == 1 and done["bytes"] == preview["bytes"]
    assert not (folder / "training" / "run-002").exists() and not (folder / "versions" / "run-002").exists()
    assert not list(folder.glob("*run-002*.gguf"))
    moved = client.get(f"/api/chats/{chat}").json()
    assert moved["ai_id"] == ai["id"] and moved["model"].endswith("run-001-Q4_K_M")  # to the newest left
    # the last trained version: the chat becomes a plain chat, and the AI cannot chat again
    client.delete(f"/api/myai/{ai['id']}/runs/run-001")
    plain = client.get(f"/api/chats/{chat}").json()
    assert plain["ai_id"] is None and plain["model"] is None
    assert client.get("/api/myai").json()["items"][0]["unusable_reason"] == "AI_NOT_TRAINED"
    assert client.delete(f"/api/myai/{ai['id']}/runs/..%5Cversions").json()["error"]["code"] == "TRAINING_INVALID"


def test_the_base_model_is_the_hugging_face_model_it_is_trained_from(client):
    ai = _create(client, base_provider="huggingface", base_model="unsloth/Qwen3-1.7B")
    assert (ai["base_provider"], ai["base_model"]) == ("huggingface", "unsloth/Qwen3-1.7B")
    bad = client.post("/api/myai", json={**FINETUNE, "base_provider": "huggingface", "base_model": "../evil"}).json()
    assert bad["error"] == {"code": "PROFILE_INVALID", "params": {"field": "base_model"}}


@respx.mock
def test_two_runs_with_the_same_file_and_lm_studio_renaming_it(client):
    ai = _create(client)
    folder = Path(ai["folder"])
    keys = {}

    def lmstudio(_req):
        import httpx

        files = sorted(folder.glob("*.gguf"))
        # one file: LM Studio names the model by its folder; two or more: by the file path
        models = [
            {
                "type": "llm",
                "publisher": "my-ai",
                "size_bytes": f.stat().st_size,
                "loaded_instances": [],
                "key": ai["slug"] if len(files) == 1 else f"my-ai/{ai['slug']}/{f.name.lower()}",
            }
            for f in files
        ]
        keys["now"] = [m["key"] for m in models]
        return httpx.Response(200, json={"models": models})

    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lmstudio)
    _export(ai, run="run-003", content=b"same model")
    client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-003"})
    chat = client.post("/api/chats").json()["id"]
    assert client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]}).json()["model"] == ai["slug"]
    # a second run that came out identical (same base, data, settings, seed)
    _export(ai, run="run-004", content=b"same model")
    r = client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-004"}).json()
    assert r["error"] == {"code": "MYAI_DUPLICATE_RUN", "params": {"run": "run-004", "same_as": "run-003"}}
    exports = {x["run"]: x for x in client.get(f"/api/myai/{ai['id']}/exports").json()}
    assert exports["run-003"]["registered"] and exports["run-004"]["duplicate_of"] == "run-003"
    # LM Studio now names run-003 by its file: registering again follows it, and its chats too
    client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-003"})
    moved = client.get(f"/api/chats/{chat}").json()["model"]
    assert moved.endswith("run-003-q4_k_m.gguf") and moved in keys["now"]
    # deleting the duplicate keeps run-003's trained version, and its name follows LM Studio again
    client.delete(f"/api/myai/{ai['id']}/runs/run-004")
    assert client.get("/api/myai").json()["items"][0]["trained"] is True
    assert client.get(f"/api/chats/{chat}").json()["model"] == ai["slug"]  # one file left: the folder name


def test_an_ai_can_have_an_emoji(client):
    ai = _create(client, icon=" 🦊 ")
    assert ai["icon"] == "🦊"  # spaces dropped
    r = client.put(f"/api/myai/{ai['id']}", json={**FINETUNE, "icon": "👩🏽‍💻"})
    assert r.status_code == 200 and r.json()["icon"] == "👩🏽‍💻"
    assert client.post(f"/api/myai/{ai['id']}/duplicate").json()["icon"] == "👩🏽‍💻"
    assert client.post("/api/myai", json={**FINETUNE, "icon": "x" * 17}).status_code in (400, 422)
