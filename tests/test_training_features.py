"""Training: machine checks, suggested settings, best checkpoint, experiment log, data
written by a bigger model, DPO from the Review page, and the forgetting check."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
import respx

from app.agent import admin
from app.errors import AppError
from app.models import Correction, EvalItem, EvalResult, EvalRun
from app.services import dpo_data, forgetting, teacher_data, training_machine
from app.services import training as service
from tests.test_training_jobs import BODY, FAKE, _ai_with_data, _lmstudio, _wait

FAKE_DPO = """
import json, sys, pathlib
cfg_path = pathlib.Path(sys.argv[sys.argv.index("--config") + 1])
cfg = json.loads(cfg_path.read_text())
run_dir = cfg_path.parent
ai = pathlib.Path(cfg["ai_folder"])
pairs = [json.loads(l) for l in (ai / "datasets" / "dpo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
print(json.dumps({"type": "log", "step": 1, "max_steps": 1, "loss": 0.6}), flush=True)
(run_dir / "adapter").mkdir(exist_ok=True)
adapter = {"r": cfg["lora_r"], "lora_alpha": cfg["lora_alpha"]}
(run_dir / "adapter" / "adapter_config.json").write_text(json.dumps(adapter))
(run_dir / "result.json").write_text(json.dumps({"status": "finished", "method": "dpo", "config": cfg,
    "dataset_card": {"counts": {"train": len(pairs), "val": 0, "test": 0}}, "best": {"step": 1, "eval_loss": 0.5}}))
print(json.dumps({"type": "done", "status": "finished"}))
"""


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    root = tmp_path / "backend"
    (root / "training").mkdir(parents=True)
    (root / "training" / "__init__.py").write_text("", encoding="utf-8")
    for name, code in {**FAKE, "train_dpo.py": FAKE_DPO}.items():
        (root / "training" / name).write_text(code, encoding="utf-8")
    monkeypatch.setattr(service, "BACKEND_ROOT", root)
    monkeypatch.setattr(service, "train_python", lambda values: Path(sys.executable))
    monkeypatch.setattr(admin, "is_elevated", lambda: False)
    monkeypatch.setattr(service, "REGISTER_RETRY_SECONDS", 0)  # no 25 s of retries when nothing is listed
    monkeypatch.setattr(training_machine, "machine_risks", lambda folder: [])
    return root


# --- A. machine checks and keeping awake -----------------------------------------------------


def test_machine_risks_disk_power_and_gpu_users(monkeypatch, tmp_path):
    monkeypatch.setattr(training_machine, "free_gb", lambda folder: 5.0)
    monkeypatch.setattr(training_machine, "on_battery", lambda: True)
    monkeypatch.setattr(training_machine, "gpu_users", lambda skip=None: [{"name": "LM Studio.exe", "mb": 3500}])
    codes = {r["code"]: r for r in training_machine.machine_risks(tmp_path)}
    assert codes["LOW_DISK"]["level"] == "high" and codes["ON_BATTERY"]["level"] == "warn"
    assert "LM Studio.exe (3500 MB)" in codes["GPU_IN_USE"]["params"]["programs"]
    monkeypatch.setattr(training_machine, "free_gb", lambda folder: 20.0)
    assert {r["code"]: r["level"] for r in training_machine.machine_risks(tmp_path)}["LOW_DISK"] == "warn"


def test_too_little_disk_refuses_the_run_even_with_start_anyway(client, fake_env, monkeypatch):
    ai = _ai_with_data(client)
    low = [{"code": "LOW_DISK", "level": "high", "params": {"free_gb": 4.0, "need_gb": 30}}]
    monkeypatch.setattr(training_machine, "machine_risks", lambda folder: low)
    r = client.post(f"/api/myai/{ai['id']}/train", json=BODY).json()
    assert r["error"]["code"] == "TRAINING_DISK_LOW"


@respx.mock
def test_the_pc_is_kept_awake_during_a_job_and_released_after(client, fake_env, monkeypatch):
    calls: list[bool] = []
    monkeypatch.setattr(training_machine, "keep_awake", lambda on: calls.append(on) or True)
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    _wait(client)
    assert calls == [True, False]


# --- C. suggested settings, D. best checkpoint -------------------------------------------------


def test_suggested_settings_follow_the_data_and_the_card(client, fake_env):
    s = training_machine.suggest(50, [300] * 50, 4.0)
    assert s["epochs"] == 3.0 and s["max_seq_length"] == 256 and s["lora_r"] == 16
    s = training_machine.suggest(5000, [3000] * 100, 16.0)
    assert s["epochs"] == 1.0 and s["max_seq_length"] == 2048 and s["lora_r"] == 32
    assert training_machine.suggest(5000, [50_000], 4.0)["max_seq_length"] == 1024  # capped by a small card
    ai = _ai_with_data(client)
    check = client.post(f"/api/myai/{ai['id']}/train/check", json=BODY).json()
    assert check["suggested"]["epochs"] == 3.0 and check["suggested"]["basis"]["records"] == 3


def test_best_checkpoint_is_read_from_the_trainer():
    from training.train_sft import best_checkpoint

    assert best_checkpoint("x/checkpoints/checkpoint-75", 0.81234) == {"step": 75, "eval_loss": 0.8123}
    assert best_checkpoint(None, None) is None and best_checkpoint("x/checkpoint-final", 1.0) is None


# --- B. experiment log -----------------------------------------------------------------------


@respx.mock
def test_runs_carry_a_note_settings_and_data_for_comparing(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    _wait(client)
    note = "Changed: 3 steps. Expected: lower loss. Happened: 0.5."
    assert client.put(f"/api/myai/{ai['id']}/runs/run-001/note", json={"note": note}).json()["note"] == note
    run = client.get(f"/api/myai/{ai['id']}/runs").json()[0]
    assert run["note"] == note and run["method"] == "sft"
    assert run["config"]["base_model"] == BODY["base_model"] and run["config"]["max_steps"] == 3
    assert client.put(f"/api/myai/{ai['id']}/runs/run-999/note", json={"note": "x"}).status_code == 400


# --- E. data written by a bigger model ----------------------------------------------------------


def test_pairs_are_read_from_the_teachers_reply():
    reply = 'Sure!\n```json\n[{"question": "ເຂົ້າໜຽວແມ່ນຫຍັງ?", "answer": "ເຂົ້າທີ່ໜຽວ"}, {"question": "", "answer": "x"}]\n```'
    assert teacher_data.parse_pairs(reply) == [{"question": "ເຂົ້າໜຽວແມ່ນຫຍັງ?", "answer": "ເຂົ້າທີ່ໜຽວ"}]
    assert teacher_data.parse_pairs("no json here") == []
    assert teacher_data.norm("What is Rice?") == teacher_data.norm("what is rice")


class Teacher:
    name = "lmstudio"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(self, model, messages, max_tokens=None, think=None):
        self.prompts.append(messages[-1]["content"])
        return self.replies.pop(0) if self.replies else "[]"


def _pairs(*qs):
    return json.dumps([{"question": q, "answer": f"answer to {q}"} for q in qs])


async def _drain(t: teacher_data.TeacherData):
    for _ in range(200):
        if not t.busy():
            return
        await asyncio.sleep(0.01)


async def test_drafts_skip_known_and_test_questions_and_wait_for_review(tmp_path):
    (tmp_path / "datasets" / "source").mkdir(parents=True)
    (tmp_path / "datasets" / "source" / "collected.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "Already here?"}, {"role": "assistant", "content": "y"}]})
        + "\n",
        encoding="utf-8",
    )
    exclude = tmp_path / "eval.jsonl"
    exclude.write_text(json.dumps({"prompt": "A test question?"}) + "\n", encoding="utf-8")
    teacher = Teacher([_pairs("already here", "A test question?", "New one 1", "New one 2"), _pairs("New one 3")])
    t = teacher_data.TeacherData()
    job = t.start("ai1", tmp_path, exclude, teacher, "big-model", "Lao rice farming", 3, "lo")
    await _drain(t)
    assert job.state == "done" and job.made == 3 and job.dropped == 2
    assert "Lao" in teacher.prompts[0] and "Lao rice farming" in teacher.prompts[0]
    drafts = teacher_data.read_drafts(tmp_path)
    assert [d["question"] for d in drafts] == ["New one 1", "New one 2", "New one 3"]
    assert drafts[0]["meta"]["source_model"] == "lmstudio:big-model"
    # nothing is training data until accepted
    assert not (tmp_path / "datasets" / "source" / "generated.jsonl").exists()
    teacher_data.accept(tmp_path, drafts[0]["id"], None, "An answer I fixed")
    teacher_data.reject(tmp_path, drafts[1]["id"])
    kept = [
        json.loads(line)
        for line in (tmp_path / "datasets/source/generated.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert kept[0]["messages"][1]["content"] == "An answer I fixed" and kept[0]["meta"]["edited"] is True
    assert [d["question"] for d in teacher_data.read_drafts(tmp_path)] == ["New one 3"]


def _source(tmp_path, rows):
    path = tmp_path / "datasets" / "source" / "manual.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    msgs = lambda q, a: {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}  # noqa: E731
    lines = [json.dumps({**msgs(q, a), "meta": {"source_kind": "human"}}, ensure_ascii=False) for q, a in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


async def test_thai_answers_are_translated_into_lao_drafts_that_replace_their_row(tmp_path):
    path = _source(tmp_path, [("ສະບາຍດີ", "ສະບາຍດີ ທ່ານ"), ("AI คืออะไร", "AI คือปัญญาประดิษฐ์")])
    translated = json.dumps({"question": "AI ແມ່ນຫຍັງ", "answer": "AI ແມ່ນປັນຍາປະດິດ"}, ensure_ascii=False)
    teacher = Teacher([f"Here it is: {translated}"])
    t = teacher_data.TeacherData()
    job = t.start_rework("ai1", tmp_path, None, teacher, "big", "translate", "manual.jsonl", "lo", 20)
    assert job.count == 1  # only the row whose answer is not in Lao
    await _drain(t)
    assert job.state == "done" and "Lao" in teacher.prompts[0] and "AI คือปัญญาประดิษฐ์" in teacher.prompts[0]
    [draft] = teacher_data.read_drafts(tmp_path)
    assert draft["question"] == "AI ແມ່ນຫຍັງ" and draft["meta"]["replaces"]["line"] == 2
    assert "AI คือ" in path.read_text(encoding="utf-8")  # nothing changes before it is accepted
    teacher_data.accept(tmp_path, draft["id"], None, None)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and rows[1]["messages"][1]["content"] == "AI ແມ່ນປັນຍາປະດິດ"
    assert rows[1]["meta"]["source_kind"] == "teacher" and rows[1]["meta"]["mode"] == "translate"
    assert "replaces" not in rows[1]["meta"]
    # every answer in Lao now: nothing left to translate
    with pytest.raises(AppError) as e:
        t.start_rework("ai1", tmp_path, None, Teacher([]), "big", "translate", "manual.jsonl", "lo", 20)
    assert e.value.code == "REWORK_NO_ROWS"
    # a row that changed since its draft was made is not overwritten
    from app.services import data_rework

    stale = [{"role": "user", "content": "AI คืออะไร"}, {"role": "assistant", "content": "AI คือปัญญาประดิษฐ์"}]
    with pytest.raises(AppError) as e:
        data_rework.replace_row(tmp_path, "manual.jsonl", 2, stale, {"messages": []})
    assert e.value.code == "DATASET_ROW_CHANGED"


async def test_questions_are_rephrased_into_new_rows_with_the_same_answer(tmp_path):
    _source(tmp_path, [("ລາຄາເທົ່າໃດ", "100 ກີບ")])
    teacher = Teacher([json.dumps(["ລາຄາເທົ່າໃດ", "ລາຄາຈັກກີບ", "ລາຄາແມ່ນເທົ່າໃດ"], ensure_ascii=False)])
    t = teacher_data.TeacherData()
    job = t.start_rework("ai1", tmp_path, None, teacher, "big", "rephrase", "manual.jsonl", "lo", 20)
    await _drain(t)
    drafts = teacher_data.read_drafts(tmp_path)
    assert job.dropped == 1  # the question itself is not a new row
    assert [d["question"] for d in drafts] == ["ລາຄາຈັກກີບ", "ລາຄາແມ່ນເທົ່າໃດ"]
    assert all(d["answer"] == "100 ກີບ" and "replaces" not in d["meta"] for d in drafts)
    teacher_data.accept_all(tmp_path)
    added = (tmp_path / "datasets/source/generated.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(added) == 2


async def test_a_teacher_that_writes_nothing_usable_fails_clearly(tmp_path):
    t = teacher_data.TeacherData()
    job = t.start("ai1", tmp_path, None, Teacher(["sorry", "no", "still no"]), "m", "topic", 5, "en")
    await _drain(t)
    assert job.state == "failed" and job.error == "GENERATE_NO_PAIRS"


async def test_drafts_from_a_document_go_passage_by_passage(tmp_path):
    parts = teacher_data.passages(["ກົດໝາຍແຮງງານ ມາດຕາ 1." * 200, "ມາດຕາ 2: ພັກ 15 ມື້.", "", "ມາດຕາ 3."])
    assert len(parts) == 2 and parts[1] == "ມາດຕາ 2: ພັກ 15 ມື້.\nມາດຕາ 3."  # short chunks joined
    teacher = Teacher([_pairs("q1", "q2", "q3", "q4", "q5"), _pairs("q6", "q1")])  # q1 again: dropped
    t = teacher_data.TeacherData()
    job = t.start_document("ai1", tmp_path, None, teacher, "big", "law.pdf", parts, 7, "lo")
    await _drain(t)
    assert (job.state, job.made, job.dropped, job.mode) == ("done", 6, 1, "document")
    assert "ມາດຕາ 2: ພັກ 15 ມື້." in teacher.prompts[1] and "law.pdf" in teacher.prompts[0]
    drafts = teacher_data.read_drafts(tmp_path)
    assert {d["meta"]["source_document"] for d in drafts} == {"law.pdf"}
    with pytest.raises(AppError) as e:
        t.start_document("ai1", tmp_path, None, teacher, "big", "empty.pdf", [], 5, "lo")
    assert e.value.code == "GENERATE_NO_TEXT"


def test_drafts_from_a_document_route(client, monkeypatch):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import Chunk, Document
    from app.routers import training as training_router

    ai = _ai_with_data(client)
    with Session(get_engine()) as s:
        doc = Document(name="rice.pdf", path="x", status="ready")
        s.add(doc)
        s.flush()
        s.add(Chunk(document_id=doc.id, ordinal=0, text="Rice is planted in June."))
        s.commit()
        doc_id = doc.id
    teacher = Teacher([_pairs("When is rice planted?")])
    monkeypatch.setattr(training_router, "get_provider", lambda name, session: teacher)
    body = {"provider": "lmstudio", "model": "big", "document_id": doc_id, "count": 1, "language": "en"}
    assert client.post(f"/api/myai/{ai['id']}/drafts/from-document", json=body).json()["job"]["mode"] == "document"
    for _ in range(100):
        data = client.get(f"/api/myai/{ai['id']}/drafts").json()
        if data["job"]["state"] != "running":
            break
        import time

        time.sleep(0.05)
    assert [d["question"] for d in data["drafts"]] == ["When is rice planted?"]
    assert "Rice is planted in June." in teacher.prompts[0]
    missing = client.post(f"/api/myai/{ai['id']}/drafts/from-document", json=body | {"document_id": "nope"})
    assert missing.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


def test_draft_routes(client, monkeypatch):
    from app.routers import training as training_router

    ai = _ai_with_data(client)
    teacher = Teacher([_pairs("How do I plant rice?")])
    monkeypatch.setattr(training_router, "get_provider", lambda name, session: teacher)
    r = client.post(
        f"/api/myai/{ai['id']}/drafts/generate",
        json={"provider": "lmstudio", "model": "qwen3-14b", "topic": "rice", "count": 1, "language": "en"},
    ).json()
    assert r["job"]["state"] == "running"
    for _ in range(100):
        data = client.get(f"/api/myai/{ai['id']}/drafts").json()
        if data["job"]["state"] != "running":
            break
        import time

        time.sleep(0.05)
    assert data["job"]["state"] == "done", data
    draft = data["drafts"][0]
    after = client.post(f"/api/myai/{ai['id']}/drafts/{draft['id']}/accept", json={}).json()
    assert after["drafts"] == []
    files = {f["name"]: f["records"] for f in client.get(f"/api/myai/{ai['id']}/dataset").json()["files"]}
    assert files["generated.jsonl"] == 1
    assert client.post(f"/api/myai/{ai['id']}/drafts/generate", json={"provider": "lmstudio", "model": "m",
                       "topic": "x", "count": 500}).status_code == 422  # fmt: skip


# --- F. DPO from the Review page ---------------------------------------------------------------


def _correction(session, q, original, corrected, enabled=True):
    session.add(Correction(question=q, original_answer=original, corrected_answer=corrected, enabled=enabled))


def test_preference_pairs_from_corrections(client, tmp_path):
    from sqlmodel import Session

    from app.db import get_engine

    with Session(get_engine()) as s:
        _correction(s, "Capital of Laos?", "Bangkok", "Vientiane")
        _correction(s, "Same?", "yes", "Yes.")  # the same answer: no preference
        _correction(s, "No original?", "", "Something")
        _correction(s, "Disabled?", "a", "b", enabled=False)
        _correction(s, "A test question?", "x", "y")
        s.commit()
        exclude = tmp_path / "eval.jsonl"
        exclude.write_text(json.dumps({"prompt": "A test question?"}) + "\n", encoding="utf-8")
        rows = dpo_data.pairs(s, exclude)
    assert len(rows) == 1
    assert rows[0] == {
        "prompt": [{"role": "user", "content": "Capital of Laos?"}],
        "chosen": [{"role": "assistant", "content": "Vientiane"}],
        "rejected": [{"role": "assistant", "content": "Bangkok"}],
    }
    counts = dpo_data.write(tmp_path, rows * 25)
    assert counts == {"train": 23, "val": 2}
    assert len((tmp_path / "datasets" / "dpo_val.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_dpo_config_and_pair_file_are_checked(tmp_path):
    from training.train_dpo import DPOConfigFile, check_pairs

    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps({"ai_folder": str(tmp_path), "run": "run-002", "base_model": "unsloth/x", "method": "dpo"})
    )
    loaded = DPOConfigFile.load(cfg)
    assert loaded.beta == 0.1 and loaded.learning_rate == 5e-6
    good = tmp_path / "dpo.jsonl"
    pair = {
        "prompt": [{"role": "user", "content": "q"}],
        "chosen": [{"role": "assistant", "content": "a"}],
        "rejected": [{"role": "assistant", "content": "b"}],
    }
    good.write_text(json.dumps(pair) + "\n", encoding="utf-8")
    assert check_pairs(good) == 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"prompt": "q", "chosen": "a"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        check_pairs(bad)


@respx.mock
def test_a_dpo_run_trains_on_the_review_pairs(client, fake_env):
    from sqlmodel import Session

    from app.db import get_engine

    ai = _ai_with_data(client)
    assert client.get(f"/api/myai/{ai['id']}/dpo").json()["pairs"] == 0
    r = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "method": "dpo"}).json()
    assert r["error"]["code"] == "DPO_NO_PAIRS"
    with Session(get_engine()) as s:
        _correction(s, "Capital of Laos?", "Bangkok", "Vientiane")
        s.commit()
    assert client.get(f"/api/myai/{ai['id']}/dpo").json()["pairs"] == 1
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    job = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "method": "dpo", "beta": 0.2}).json()
    done = _wait(client)
    assert done["status"] == "finished", done
    cfg = json.loads((Path(ai["folder"]) / f"training/{job['run']}/config.json").read_text())
    assert cfg["method"] == "dpo" and cfg["beta"] == 0.2
    run = client.get(f"/api/myai/{ai['id']}/runs").json()[0]
    assert run["method"] == "dpo" and run["best"] == {"step": 1, "eval_loss": 0.5}


# --- G. forgetting check ------------------------------------------------------------------------


def test_the_general_set_is_made_once_and_never_trained_on(client):
    from sqlmodel import Session, select

    from app.db import get_engine

    with Session(get_engine()) as s:
        first = forgetting.ensure_set(s)
        again = forgetting.ensure_set(s)
        items = s.exec(select(EvalItem).where(EvalItem.set_id == first.id)).all()
    assert first.id == again.id and len(items) == len(forgetting.STARTER) + len(forgetting.EXTRA)
    langs = [i.language for i in items]
    assert langs.count("lo") > len(items) / 2  # most of it in Lao
    assert {json.loads(i.tags)[0] for i in items} >= {"math", "instructions", "knowledge", "lao", "thai", "english"}
    ai = _ai_with_data(client)
    with Session(get_engine()) as s:
        from app.models import AIProfile
        from app.services import myai as myai_service

        path = myai_service.write_eval_exclude(s, s.get(AIProfile, ai["id"]))
    excluded = [json.loads(line)["prompt"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert "What is the capital of Laos?" in excluded


def test_the_report_flags_a_category_that_dropped(client):
    from sqlmodel import Session, select

    from app.db import get_engine

    with Session(get_engine()) as s:
        general = forgetting.ensure_set(s)
        items = {json.loads(i.tags)[0]: i for i in s.exec(select(EvalItem).where(EvalItem.set_id == general.id))}
        targets = [{"provider": "lmstudio", "model": "v1"}, {"provider": "lmstudio", "model": "v2"}]
        run = EvalRun(set_id=general.id, status="done", models_json=json.dumps(targets))
        s.add(run)
        s.flush()
        for model, lao, math in (("v1", 1.0, 1.0), ("v2", 0.0, 1.0)):
            s.add(EvalResult(run_id=run.id, item_id=items["lao"].id, model=model, provider="lmstudio", auto_score=lao,
                             output="", ordinal=0))  # fmt: skip
            s.add(EvalResult(run_id=run.id, item_id=items["math"].id, model=model, provider="lmstudio", auto_score=math,
                             output="", ordinal=0))  # fmt: skip
        s.commit()
        run_id = run.id
    rep = client.get(f"/api/evals/runs/{run_id}/forgetting").json()
    assert rep["table"]["lao"] == {"v1": 100.0, "v2": 0.0} and rep["table"]["math"] == {"v1": 100.0, "v2": 100.0}
    assert rep["drops"] == [{"tag": "lao", "before": 100.0, "after": 0.0}] and rep["warn_points"] == 10


# --- The GGUF quantization is chosen per run ---------------------------------


@respx.mock
def test_the_chosen_quantization_goes_to_the_export(client, fake_env):
    ai = _ai_with_data(client)
    assert client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "quant": "q3_tiny"}).status_code == 422
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    job = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "quant": "q8_0"}).json()
    assert _wait(client)["status"] == "finished"
    cfg = json.loads((Path(ai["folder"]) / f"training/{job['run']}/config.json").read_text())
    assert cfg["quant"] == "q8_0"
    export_args = json.loads((Path(ai["folder"]) / f"training/{job['run']}/export-args.json").read_text())
    assert export_args[export_args.index("--quant") + 1] == "q8_0"
    assert client.get(f"/api/myai/{ai['id']}/runs").json()[0]["config"]["quant"] == "q8_0"


# --- Locked evaluation sets, data snapshots, near duplicates ------------------


def test_a_locked_set_cannot_change_and_a_new_version_copies_it(client):
    body = {
        "name": "Lao v1",
        "items": [{"prompt": "ສະບາຍດີ", "reference": "hello", "checks": [], "language": "lo", "tags": []}],
    }
    s = client.post("/api/evals/sets", json=body).json()
    assert s["locked"] is False and s["version"] == 1
    assert client.post(f"/api/evals/sets/{s['id']}/lock").json()["locked"] is True
    r = client.put(f"/api/evals/sets/{s['id']}", json={**body, "name": "changed"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "EVAL_SET_LOCKED"
    v2 = client.post(f"/api/evals/sets/{s['id']}/new-version").json()
    assert v2["name"] == "Lao v2" and v2["version"] == 2 and v2["locked"] is False and v2["parent_id"] == s["id"]
    assert client.get(f"/api/evals/sets/{v2['id']}").json()["items"][0]["prompt"] == "ສະບາຍດີ"
    assert client.put(f"/api/evals/sets/{v2['id']}", json={**body, "name": "Lao v2"}).status_code == 200


def test_an_evaluation_run_records_the_sets_hash(client):
    from sqlmodel import Session

    from app.db import get_engine
    from app.routers.evals import set_hash

    body = {"name": "S", "items": [{"prompt": "1+1?", "reference": "2", "checks": [], "language": "en", "tags": []}]}
    s = client.post("/api/evals/sets", json=body).json()
    with Session(get_engine()) as session:
        before = set_hash(session, s["id"])
    client.put(f"/api/evals/sets/{s['id']}", json={**body, "items": [{**body["items"][0], "reference": "two"}]})
    with Session(get_engine()) as session:
        assert set_hash(session, s["id"]) != before
    run = client.post(
        "/api/evals/runs", json={"set_id": s["id"], "targets": [{"provider": "ollama", "model": "m"}]}
    ).json()
    assert len(run["set_hash"]) == 64


@respx.mock
def test_a_run_records_exactly_which_data_it_trained_on(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    _wait(client)
    snap = client.get(f"/api/myai/{ai['id']}/runs").json()[0]["snapshot"]
    assert snap["train.jsonl"]["rows"] == 3 and len(snap["train.jsonl"]["sha256"]) == 64


def test_near_duplicate_questions_between_train_and_test_are_reported():
    from training.prepare import near_duplicates

    def rec(q):
        return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": "a"}]}

    out = near_duplicates([rec("ປູກເຂົ້າໜຽວແນວໃດ?")], [rec("ປູກເຂົ້າໜຽວແນວໃດ ?"), rec("ມື້ນີ້ອາກາດເປັນແນວໃດ?")])
    assert out["checked"] and out["count"] == 1 and out["examples"][0]["train"] == "ປູກເຂົ້າໜຽວແນວໃດ?"


# --- The example bank ---------------------------------------------------------


@respx.mock
def test_a_chat_of_my_ai_gets_similar_reviewed_examples_but_never_test_questions(client):
    from tests.test_knowledge import OLLAMA, ollama_reply

    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion"]})
    ai = client.post("/api/myai", json={"name": "Rice", "method": "finetune", "base_provider": "ollama",
                                        "base_model": "a:1b"}).json()  # fmt: skip
    for q, a in (("ປູກເຂົ້າໜຽວແນວໃດ?", "ແຊ່ເມັດພັນໄວ້ໜຶ່ງຄືນ ແລ້ວຫວ່ານ."), ("What is the capital of Laos?", "Vientiane.")):
        msgs = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
        client.post(f"/api/myai/{ai['id']}/dataset/records", json=msgs)
    # a question in the test split is never shown as an example
    (Path(ai["folder"]) / "datasets").mkdir(exist_ok=True)
    test_rec = {
        "messages": [{"role": "user", "content": "What is the capital of Laos?"}, {"role": "assistant", "content": "x"}]
    }
    (Path(ai["folder"]) / "datasets" / "test.jsonl").write_text(json.dumps(test_rec) + "\n", encoding="utf-8")
    chat = client.post("/api/chats").json()
    # (a chat uses an AI once it is trained: here a trained version is added directly)
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import AIVersion

    with Session(get_engine()) as s:
        deployed = json.dumps({"deploy_provider": "ollama", "deploy_model": "a:1b"})
        s.add(AIVersion(ai_id=ai["id"], version=99, kind="merged", config_json=deployed))
        s.commit()
    assert client.patch(f"/api/chats/{chat['id']}", json={"ai_id": ai["id"]}).json()["ai_id"] == ai["id"]
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "ປູກເຂົ້າໜຽວແນວໃດ"})
    system = json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    assert "ແຊ່ເມັດພັນໄວ້ໜຶ່ງຄືນ" in system and "examples of good answers" in system
    reply = client.get(f"/api/chats/{chat['id']}").json()["messages"][-1]
    assert reply["prompt_parts"]["examples"][0]["question"] == "ປູກເຂົ້າໜຽວແນວໃດ?"
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "What is the capital of Laos"})
    assert "Vientiane." not in json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    # the switch turns it off
    body = {k: ai[k] for k in ("name", "method", "base_provider", "base_model", "system_prompt", "use_knowledge",
                               "use_memory", "agent_mode", "pivot_lang", "license_note", "eval_set_id")}  # fmt: skip
    assert client.put(f"/api/myai/{ai['id']}", json={**body, "example_bank": False}).json()["example_bank"] is False
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "ປູກເຂົ້າໜຽວແນວໃດ"})
    assert "examples of good answers" not in json.loads(route.calls[-1].request.content)["messages"][0]["content"]


# --- General data mix ("replay") ---------------------------------------------


def _conv(q, a="answer"):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}


def test_general_rows_go_to_train_only_as_the_chosen_share(tmp_path):
    from training import prepare

    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps(_conv(f"own question {i}")) + "\n" for i in range(36)), encoding="utf-8")
    mix = tmp_path / "general.jsonl"
    rows = [_conv(f"general question {i}") for i in range(20)] + [_conv("own question 3", "general answer")]
    mix.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    exclude = tmp_path / "eval.jsonl"
    exclude.write_text(json.dumps({"prompt": "general question 0"}) + "\n", encoding="utf-8")
    out = prepare.prepare([data], [exclude], 0.1, 0.1, 3407, 8000, mix, 0.1)
    parts = out["parts"]
    general = [r for r in parts["train"] if r["source"] == "general-mix"]
    own = len(parts["train"]) - len(general)
    # 10% of the train split; never in val or test; never a question of the data or of an eval set
    assert out["general_mix"]["rows"] == len(general) == round(0.1 * own / 0.9)
    assert not any(r["source"] == "general-mix" for r in parts["val"] + parts["test"])
    questions = {r["messages"][0]["content"] for r in general}
    assert "general question 0" not in questions and "own question 3" not in questions
    assert prepare.mix_rows(0.2, 8, 100) == 2 and prepare.mix_rows(0.2, 80, 5) == 5
    assert prepare.mix_rows(0.1, 0, 100) == 0
    assert "general_mix" not in prepare.prepare([data], [], 0.1, 0.1, 3407, 8000)


class Base:
    name = "lmstudio"

    def __init__(self, answer="An answer."):
        self.answer = answer
        self.calls = 0

    async def complete(self, model, messages, max_tokens=None, think=None):
        self.calls += 1
        return self.answer


async def _drain_mix(m):
    for _ in range(500):
        if not m.busy():
            return
        await asyncio.sleep(0.01)


async def test_the_base_model_answers_the_general_prompts_once(tmp_path):
    from app.services import general_mix

    m = general_mix.GeneralMix()
    base = Base()
    job = m.start("ai1", tmp_path, base, "qwen3-4b")
    with pytest.raises(AppError):
        m.start("ai1", tmp_path, base, "qwen3-4b")  # one job at a time
    await _drain_mix(m)
    assert job.state == "done" and base.calls == len(general_mix.PROMPTS) == job.done
    rows = general_mix.read_mix(tmp_path)
    assert len(rows) == len(general_mix.PROMPTS) and rows[0]["meta"]["source_kind"] == "replay"
    assert general_mix.status(tmp_path) == {"rows": len(rows), "prompts": len(rows), "model": "lmstudio:qwen3-4b"}
    # nothing usable: it fails and keeps what was there
    job = m.start("ai1", tmp_path, Base(""), "broken")
    await _drain_mix(m)
    assert job.state == "failed" and job.error == "GENERAL_MIX_EMPTY"
    assert len(general_mix.read_mix(tmp_path)) == len(rows)


@respx.mock
def test_a_run_with_a_general_mix_gives_it_to_prepare(client, fake_env):
    from app.services import general_mix

    ai = _ai_with_data(client)
    folder = Path(ai["folder"])
    assert client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "general_mix": 0.5}).status_code == 422
    r = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "general_mix": 0.1}).json()
    assert r["error"]["code"] == "GENERAL_MIX_MISSING"
    general_mix.mix_path(folder).parent.mkdir(parents=True, exist_ok=True)
    general_mix.mix_path(folder).write_text(json.dumps(_conv("general")) + "\n", encoding="utf-8")
    assert client.get(f"/api/myai/{ai['id']}/general-mix").json()["rows"] == 1
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    job = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "general_mix": 0.1}).json()
    assert _wait(client)["status"] == "finished"
    args = json.loads((folder / "datasets" / "prepare-args.json").read_text())
    assert args[args.index("--mix") + 1] == str(general_mix.mix_path(folder))
    assert args[args.index("--mix-share") + 1] == "0.1"
    cfg = json.loads((folder / f"training/{job['run']}/config.json").read_text())
    assert cfg["general_mix"] == 0.1
    assert client.get(f"/api/myai/{ai['id']}/runs").json()[0]["config"]["general_mix"] == 0.1


@respx.mock
def test_the_real_training_scripts_accept_every_key_the_app_writes(client, fake_env):
    """The fake scripts above take any config; the real ones refuse unknown keys (BAD_CONFIG)."""
    from training import train_dpo, train_sft

    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    job = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "samples": True}).json()
    assert _wait(client)["status"] == "finished"
    path = Path(ai["folder"]) / f"training/{job['run']}/config.json"
    written = json.loads(path.read_text())
    assert written["data_snapshot"] and 1 <= len(written["sample_prompts"]) <= 3
    # as a run started from a checkpoint of another one writes it
    path.write_text(json.dumps({**written, "from_run": "run-000", "from_step": 25,
                                "init_adapter": "training/run-000/checkpoints/checkpoint-25"}))  # fmt: skip
    train_sft.Config.load(path)
    cfg = json.loads(path.read_text())
    cfg.update(method="dpo", beta=0.1)
    cfg.pop("early_stop_patience")  # the app writes it for SFT runs only
    cfg.pop("sample_prompts")
    path.write_text(json.dumps(cfg))
    train_dpo.DPOConfigFile.load(path)


def test_a_base_model_bigger_than_the_card_is_a_high_risk(client, monkeypatch):
    from app import system

    assert training_machine.params_from_name("unsloth/gemma-3-4b-it") == 4.0
    assert training_machine.params_from_name("unsloth/Qwen2.5-0.5B-Instruct") == 0.5
    assert training_machine.params_from_name("unsloth/Phi-4-mini-instruct") is None
    assert training_machine.model_too_big(0.5, 4.0) is None and training_machine.model_too_big(4.0, 16.0) is None
    ai = _ai_with_data(client)
    monkeypatch.setattr(training_machine, "machine_risks", lambda folder: [])
    monkeypatch.setattr(system, "gpu_info", lambda: {"status": "ok", "vram_total_bytes": 4 * 1024**3})
    body = {**BODY, "base_model": "unsloth/gemma-3-4b-it"}
    risks = {r["code"]: r for r in client.post(f"/api/myai/{ai['id']}/train/check", json=body).json()["risks"]}
    assert risks["TOO_BIG_FOR_GPU"]["level"] == "high"
    assert risks["TOO_BIG_FOR_GPU"]["params"] == {"need_gb": 4.3, "vram_gb": 4.0}
    small = client.post(f"/api/myai/{ai['id']}/train/check", json=BODY).json()["risks"]
    assert "TOO_BIG_FOR_GPU" not in {r["code"] for r in small}


@respx.mock
def test_the_job_keeps_learning_rate_grad_norm_epoch_and_checkpoints(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    job = _wait(client)
    assert job["epoch"] == 1.0 and job["checkpoints"] == [2] and job["best_step"] == 2
    first = job["history"][0]
    assert first["loss"] == 1.5 and first["learning_rate"] == 2e-4 and first["grad_norm"] == 1.5
    assert first["epoch"] == pytest.approx(1 / 3)
    # numbers that come only with an evaluation are not mixed into a train point
    point = service.add_point([], {"step": 5, "eval_loss": 0.8, "learning_rate": 1e-4})
    assert point == [{"step": 5, "eval_loss": 0.8}]


@respx.mock
def test_the_lao_spelling_setting_reaches_prepare(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    args_file = Path(ai["folder"]) / "datasets" / "prepare-args.json"
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    _wait(client)
    assert "--no-lao-normalize" not in json.loads(args_file.read_text())
    assert client.patch("/api/settings", json={"training.lao_normalize": False}).status_code == 200
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    _wait(client)
    assert "--no-lao-normalize" in json.loads(args_file.read_text())


async def test_no_topic_writes_questions_like_the_ais_own_data(tmp_path):
    t = teacher_data.TeacherData()
    with pytest.raises(AppError):  # nothing to copy the subjects from
        t.start("ai1", tmp_path, None, Teacher([]), "m", "  ", 1, "lo")
    (tmp_path / "datasets" / "source").mkdir(parents=True)
    rows = [_conv(f"ເຂົ້າໜຽວ {i}?", "y") for i in range(3)]
    (tmp_path / "datasets/source/collected.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    teacher = Teacher([_pairs("ຄຳຖາມໃໝ່?")])
    job = t.start("ai1", tmp_path, None, teacher, "m", "", 1, "lo")
    await _drain(t)
    assert job.state == "done" and "ເຂົ້າໜຽວ" in teacher.prompts[0] and "own data" in teacher.prompts[0]
    # Lao examples, Thai asked: the teacher is told to write Thai anyway
    teacher = Teacher([_pairs("ใหม่?")])
    t.start("ai1", tmp_path, None, teacher, "m", "", 1, "th")
    await _drain(t)
    assert "Language: Thai" in teacher.prompts[0] and "also when the topic or its" in teacher.prompts[0]


def test_all_drafts_accepted_or_rejected_at_once(tmp_path):
    drafts = [{"id": f"d{i}", "question": f"q{i}", "answer": "a", "meta": {}} for i in range(3)]
    teacher_data.write_drafts(tmp_path, drafts)
    assert teacher_data.accept_all(tmp_path) == 3 and teacher_data.read_drafts(tmp_path) == []
    kept = (tmp_path / "datasets/source/generated.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(kept) == 3 and json.loads(kept[0])["meta"]["accepted_unread"] is True
    teacher_data.write_drafts(tmp_path, drafts)
    assert teacher_data.reject_all(tmp_path) == 3 and teacher_data.read_drafts(tmp_path) == []
    assert len((tmp_path / "datasets/source/generated.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_a_general_set_made_before_the_extra_questions_gets_them_once(client):
    from sqlmodel import Session, select

    from app.db import get_engine

    with Session(get_engine()) as s:
        old = forgetting.EvalSet(name=forgetting.SET_NAME)
        s.add(old)
        s.flush()
        for i, item in enumerate(forgetting.STARTER):
            s.add(forgetting._item(old.id, i, item))
        s.commit()
        forgetting.ensure_set(s)
        count = len(s.exec(select(EvalItem).where(EvalItem.set_id == old.id)).all())
        assert count == len(forgetting.STARTER) + len(forgetting.EXTRA)
        # one extra question deleted by the user: not added back
        gone = s.exec(select(EvalItem).where(EvalItem.prompt == forgetting.EXTRA[0]["prompt"])).first()
        s.delete(gone)
        s.commit()
        forgetting.ensure_set(s)
        assert len(s.exec(select(EvalItem).where(EvalItem.set_id == old.id)).all()) == count - 1


def test_a_teacher_grades_the_quick_test_against_the_datas_answers(client, monkeypatch):
    from app.routers import training as training_router

    ai = _ai_with_data(client)
    run_dir = Path(ai["folder"]) / "training/run-001"
    run_dir.mkdir(parents=True)
    answers = [
        {"question": "q1", "answer": "right", "reference": "right", "problems": []},
        {"question": "q2", "answer": "wrong", "reference": "right", "problems": []},
        {"question": "ສະບາຍດີ", "answer": "hi", "problems": []},  # a general question: no reference
    ]
    (run_dir / "quick-test.json").write_text(json.dumps({"answers": answers, "good": 3}), encoding="utf-8")
    teacher = Teacher(["5", "Score: 2"])
    monkeypatch.setattr(training_router, "get_provider", lambda name, session: teacher)
    url = f"/api/myai/{ai['id']}/runs/run-001/grade"
    out = client.post(url, json={"provider": "lmstudio", "model": "big"}).json()
    assert [a.get("grade") for a in out["answers"]] == [5.0, 2.0, None]
    assert out["grade"] == 3.5 and out["graded_by"] == "lmstudio:big" and len(teacher.prompts) == 2
    assert client.get(f"/api/myai/{ai['id']}/runs").json()[0]["quick_test"]["grade"] == 3.5
    missing = client.post(f"/api/myai/{ai['id']}/runs/run-009/grade", json={"provider": "lmstudio", "model": "big"})
    assert missing.json()["error"]["code"] == "QUICK_TEST_MISSING"
