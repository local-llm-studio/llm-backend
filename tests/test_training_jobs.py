"""The in-app training job, with a fake training package in place of the real scripts (no GPU):
each fake script prints the same JSON lines and writes the same files as the real one."""

import json
import sys
import time
from pathlib import Path

import pytest
import respx

from app.agent import admin
from app.errors import AppError
from app.services import training as service

FAKE = {
    "doctor.py": """
import json, os
print(json.dumps({"type": "doctor", "ready": os.environ.get("FAKE_NOT_READY") is None,
                  "issues": [{"level": "fail", "code": "NO_NVIDIA_GPU"}] if os.environ.get("FAKE_NOT_READY") else []}))
""",
    "prepare.py": """
import json, sys, pathlib
args = sys.argv[1:]
ai = pathlib.Path(args[args.index("--ai") + 1])
(ai / "datasets" / "card.json").write_text(json.dumps({"counts": {"train": 3}, "excluded": "--exclude" in args}))
(ai / "datasets" / "prepare-args.json").write_text(json.dumps(args))
(ai / "datasets" / "train.jsonl").write_text(chr(10).join(['{"messages": []}'] * 3) + chr(10))
print(json.dumps({"type": "prepared", "counts": {"train": 3}, "exclude": "--exclude" in args}))
""",
    "train_sft.py": """
import json, os, sys, pathlib, time
cfg_path = pathlib.Path(sys.argv[sys.argv.index("--config") + 1])
cfg = json.loads(cfg_path.read_text())
run_dir = cfg_path.parent
print("Unsloth: a line that is not JSON")
time.sleep(float(cfg.get("_before", 0)))  # loading the model
for step in range(1, 4):
    if (run_dir / "STOP").exists():
        status = "stopped"; break
    event = {"type": "log", "step": step, "max_steps": 3, "loss": 2.0 - step * 0.5, "vram_peak_bytes": 10**9,
             "learning_rate": 2e-4, "grad_norm": 1.5, "epoch": step / 3}
    print(json.dumps(event), flush=True)
    if step == 2:
        print(json.dumps({"type": "checkpoint", "step": 2, "best": {"step": 2, "eval_loss": 0.9}}), flush=True)
        if (run_dir / "STOP_AT_SAVE").exists():  # "stop at the next checkpoint"
            status = "stopped"; break
        if os.environ.get("FAKE_AUTO_STOP"):  # the watchdog: a spike, then saved and ended
            (run_dir / "STOP").write_text("grad_spike")
            print(json.dumps({"type": "auto_stop", "reason": "grad_spike", "value": 42.0, "step": 2}), flush=True)
    time.sleep(float(cfg.get("_sleep", 0)))
else:
    status = "finished"
(run_dir / "adapter").mkdir(exist_ok=True)
adapter = {"r": cfg["lora_r"], "lora_alpha": cfg["lora_alpha"]}
(run_dir / "adapter" / "adapter_config.json").write_text(json.dumps(adapter))
(run_dir / "result.json").write_text(json.dumps({"status": status, "measured": {"seconds": 1}, "config": cfg}))
print(json.dumps({"type": "done", "status": status}))
""",
    "export.py": """
import json, sys, pathlib, hashlib
args = sys.argv[1:]
ai = pathlib.Path(args[args.index("--ai") + 1]); run = args[args.index("--run") + 1]
(ai / "training" / run / "export-args.json").write_text(json.dumps(args))
manifest = json.loads((ai / "ai.json").read_text(encoding="utf-8"))
gguf = ai / f"{ai.name}-{run}-Q4_K_M.gguf"
gguf.write_bytes(b"GGUF" * 10)
version = ai / "versions" / run
version.mkdir(parents=True, exist_ok=True)
(version / "version.json").write_text(json.dumps({"format": "local-llm-studio.ai-version/1", "ai_id": manifest["id"],
    "run": run, "kind": "merged", "file": gguf.name, "sha256": hashlib.sha256(gguf.read_bytes()).hexdigest(),
    "bytes": gguf.stat().st_size, "deploy": {"ollama": "x"}}))
print(json.dumps({"type": "exported", "file": str(gguf)}))
""",
    "count_tokens.py": """
import json, sys
args = sys.argv[1:]
if "unsloth/not-downloaded" in args:
    print(json.dumps({"type": "error", "code": "TOKENIZER_MISSING"})); sys.exit(2)
print(json.dumps({"type": "tokens", "rows": 3, "over": 1, "p50": 40, "p95": 700, "max": 700,
                  "max_length": int(args[args.index("--max-length") + 1]), "files": {}, "examples": []}))
""",
}


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    root = tmp_path / "backend"
    (root / "training").mkdir(parents=True)
    (root / "training" / "__init__.py").write_text("", encoding="utf-8")
    for name, code in FAKE.items():
        (root / "training" / name).write_text(code, encoding="utf-8")
    monkeypatch.setattr(service, "BACKEND_ROOT", root)
    monkeypatch.setattr(service, "train_python", lambda values: Path(sys.executable))
    monkeypatch.setattr(admin, "is_elevated", lambda: False)
    monkeypatch.setattr(service, "REGISTER_RETRY_SECONDS", 0)  # no 25 s of retries when nothing is listed
    return root


@pytest.fixture
def no_model_apps(monkeypatch):
    """Tests that do not fake LM Studio or Ollama: never reach the ones running on this PC (a busy
    LM Studio made the register step outlast the test)."""
    from app.routers import myai as myai_router

    async def nowhere(*_a, **_k):
        return None

    monkeypatch.setattr(myai_router, "_deployed", nowhere)


def _ai_with_data(client):
    ai = client.post(
        "/api/myai", json={"name": "Lao", "method": "finetune", "base_provider": "lmstudio", "base_model": "qwen3-4b"}
    ).json()
    for q in ("q1", "q2", "q3"):  # three: enough for a validation part (a run never starts without one)
        msgs = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": "a"}]}
        client.post(f"/api/myai/{ai['id']}/dataset/records", json=msgs)
    return ai


def _wait(client, until=("finished", "failed", "stopped"), timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get("/api/training").json()["job"]
        if job and job["status"] in until:
            return job
        time.sleep(0.1)
    raise AssertionError("training job did not end")


BODY = {"base_model": "unsloth/Qwen2.5-0.5B-Instruct", "max_steps": 3, "unload_models": False, "confirm_risks": True}


@respx.mock
def test_a_job_runs_every_step_and_registers_the_result(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    job = client.post(f"/api/myai/{ai['id']}/train", json=BODY).json()
    assert job["run"] == "run-001" and job["status"] == "running"
    done = _wait(client)
    assert done["status"] == "finished", done
    assert (done["step"], done["max_steps"], done["loss"]) == (3, 3, 0.5) and done["registered"] is True
    assert [(p["step"], p["loss"]) for p in done["history"]] == [(1, 1.5), (2, 1.0), (3, 0.5)]
    assert "Unsloth: a line that is not JSON" in done["log"]
    cfg = json.loads((Path(ai["folder"]) / "training/run-001/config.json").read_text())
    assert cfg["base_model"] == BODY["base_model"] and cfg["max_steps"] == 3
    # stops when the validation loss stops improving (on unless switched off), and the trainer accepts it
    from training.train_sft import Config

    assert cfg["early_stop_patience"] == 3
    assert Config.load(Path(ai["folder"]) / "training/run-001/config.json").early_stop_patience == 3
    # a known model family: only the answers are learned (its chat markers)
    assert cfg["responses_only"]["response_part"] == "<|im_start|>assistant" + chr(10)
    runs = client.get(f"/api/myai/{ai['id']}/runs").json()
    assert runs[0]["run"] == "run-001" and runs[0]["status"] == "finished" and runs[0]["exported"]
    assert client.get("/api/myai").json()["items"][0]["trained"] is True
    # the next job gets the next run name
    respx.get("http://localhost:1234/api/v1/models").respond(json={"models": []})
    assert client.post(f"/api/myai/{ai['id']}/train", json=BODY).json()["run"] == "run-002"
    _wait(client)


def _lmstudio(ai):
    import httpx

    files = list(Path(ai["folder"]).glob("*.gguf"))
    models = [{"type": "llm", "publisher": "my-ai", "key": ai["slug"], "size_bytes": f.stat().st_size} for f in files]
    return httpx.Response(200, json={"models": models})


def test_a_failed_check_stops_before_training(client, fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_NOT_READY", "1")
    ai = _ai_with_data(client)
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    done = _wait(client)
    assert done["status"] == "failed" and done["stage"] == "doctor"
    assert done["error"] == {
        "code": "TRAINING_PREFLIGHT_FAILED",
        "params": {"issues": [{"level": "fail", "code": "NO_NVIDIA_GPU"}]},
    }
    assert not (Path(ai["folder"]) / "training" / "run-001" / "config.json").exists()


def test_rules_before_a_job_starts(client, fake_env, monkeypatch):
    ai = client.post(
        "/api/myai", json={"name": "Empty", "method": "finetune", "base_provider": "lmstudio", "base_model": "x"}
    ).json()
    assert client.post(f"/api/myai/{ai['id']}/train", json=BODY).json()["error"]["code"] == "DATASET_EMPTY"
    ai = _ai_with_data(client)
    bad = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "base_model": "../../evil"}).json()
    assert bad["error"] == {"code": "TRAINING_INVALID", "params": {"field": "base_model"}}
    monkeypatch.setattr(service, "train_python", lambda values: Path("C:/nope/python.exe"))
    assert client.post(f"/api/myai/{ai['id']}/train", json=BODY).json()["error"]["code"] == "TRAINING_ENV_MISSING"


def test_stop_during_training_saves_and_ends(client, fake_env):
    ai = _ai_with_data(client)
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    # make the fake training slow once its config exists, then ask it to stop
    cfg = Path(ai["folder"]) / "training/run-001/config.json"
    end = time.time() + 10
    while not cfg.exists() and time.time() < end:
        time.sleep(0.02)
    data = json.loads(cfg.read_text())
    cfg.write_text(json.dumps({**data, "_sleep": 0.5}))
    _wait(client, until=("running",))
    time.sleep(0.3)
    client.post("/api/training/stop")
    done = _wait(client)
    assert done["status"] == "stopped" and done["registered"] is False
    bad = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "resume_run": "../x"}).json()
    assert bad["error"]["code"] == "TRAINING_INVALID"


def test_stop_before_the_first_step_ends_at_once(client, fake_env):
    """While the model still loads there is nothing to save: the script is not waited for."""
    ai = _ai_with_data(client)
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    cfg = Path(ai["folder"]) / "training/run-001/config.json"
    end = time.time() + 10
    while not cfg.exists() and time.time() < end:
        time.sleep(0.02)
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "_before": 60}))
    _wait(client, until=("running",))
    while client.get("/api/training").json()["job"]["stage"] != "train" and time.time() < end:
        time.sleep(0.05)
    time.sleep(0.5)
    started = time.time()
    client.post("/api/training/stop")
    done = _wait(client, timeout=15)
    assert done["status"] == "stopped" and done["step"] is None and time.time() - started < 15


def test_training_python_setting_must_be_a_python(client, tmp_path):
    assert (
        client.patch("/api/settings", json={"training.python": "relative/python.exe"}).json()["error"]["code"]
        == "INVALID_SETTING"
    )
    other = tmp_path / "notepad.exe"
    other.write_bytes(b"x")
    assert (
        client.patch("/api/settings", json={"training.python": str(other)}).json()["error"]["code"] == "INVALID_SETTING"
    )
    assert client.patch("/api/settings", json={"training.python": sys.executable}).status_code == 200


def test_events_after_a_progress_bar_on_the_same_line_are_read():
    line = ' 30%|###       | 18/60 [01:07<01:54,  2.66s/it]{"type": "log", "step": 18, "max_steps": 60, "loss": 0.27}'
    assert service._event(line) == {"type": "log", "step": 18, "max_steps": 60, "loss": 0.27}
    assert service._event("{'loss': '0.3536'}") is None  # the trainer's own dict print, not ours
    assert service._event("plain text") is None


def test_loss_history_keeps_only_reported_numbers():
    h = service.add_point([], {"step": 1, "loss": 2.0, "epoch": 0.1})
    h = service.add_point(h, {"step": 1, "eval_loss": 2.2})
    assert h == [{"step": 1, "loss": 2.0, "epoch": 0.1}, {"step": 1, "eval_loss": 2.2}]
    # no step, no loss, or a value that is not a finite number: nothing is added
    for bad in ({"loss": 1.0}, {"step": 2}, {"step": 2, "loss": float("nan")}, {"step": 2, "loss": "1.0"}):
        assert service.add_point(h, bad) == h
    # a resumed run repeats steps after its checkpoint: the new numbers replace the old ones
    h = service.add_point(h, {"step": 2, "loss": 1.5})
    h = service.add_point(h, {"step": 3, "loss": 1.2})
    assert service.add_point(h, {"step": 2, "loss": 1.4})[-1] == {"step": 2, "loss": 1.4}
    assert [p["step"] for p in service.add_point(h, {"step": 2, "loss": 1.4})] == [1, 1, 2]


def test_loss_history_is_thinned_but_keeps_evaluations_and_the_latest():
    h: list = []
    for step in range(1, service.HISTORY_MAX + 2):
        h = service.add_point(h, {"step": step, "loss": 1.0})
        if step % 100 == 0:
            h = service.add_point(h, {"step": step, "eval_loss": 1.1})
    assert len(h) <= service.HISTORY_MAX
    assert len([p for p in h if "eval_loss" in p]) == service.HISTORY_MAX // 100
    assert h[-1]["step"] == service.HISTORY_MAX + 1


def test_setup_runs_only_prepared_commands(client, monkeypatch):
    from app.services import setup_tasks

    monkeypatch.setattr(setup_tasks, "python_spec", lambda: "py -3.11")
    argv = setup_tasks.command("train_env", "cu128")
    assert argv[argv.index("-Cuda") + 1] == "cu128" and argv[argv.index("-File") + 1].endswith("setup_env.ps1")
    assert argv[argv.index("-Venv") + 1].endswith(".venv-train")
    monkeypatch.setattr(setup_tasks, "python_spec", lambda: None)
    with pytest.raises(AppError) as e:
        setup_tasks.command("train_env", "cu126")
    assert e.value.code == "PYTHON_FOR_TRAINING_MISSING"  # e.g. only the desktop's embedded Python
    monkeypatch.setattr(setup_tasks, "python_spec", lambda: "py -3.11")
    for bad in ("cu12; rm", "128", "cu1280"):
        with pytest.raises(AppError):
            setup_tasks.command("train_env", bad)
    assert client.post("/api/training/setup/anything", json={}).status_code == 404
    # a task streams its output (pip's \r progress bars become separate lines) and ends
    code = "import sys; sys.stdout.write('10%' + chr(13) + '50%' + chr(13) + '100%' + chr(10)); print('done')"
    monkeypatch.setattr(setup_tasks, "command", lambda task, cuda: [sys.executable, "-c", code])
    assert client.post("/api/training/setup/llama_cpp", json={}).json()["status"] == "running"
    end = time.time() + 20
    while time.time() < end:
        task = client.get("/api/training/setup").json()["task"]
        if task["status"] != "running":
            break
        time.sleep(0.1)
    assert task["status"] == "finished", task
    assert task["output"][-4:] == ["10%", "50%", "100%", "done"]
    status = client.get("/api/training/setup").json()
    assert set(status) >= {"python_found", "llama_cpp", "visual_cpp", "git"}


def test_doctor_works_before_the_training_environment_exists(client, monkeypatch):
    monkeypatch.setattr(service, "train_python", lambda values: Path("C:/no/such/python.exe"))
    report = client.post("/api/training/doctor").json()
    assert report["type"] == "doctor" and report["ready"] is False  # the app's Python: no training libraries


def test_llama_cpp_zip_is_extracted_flat(tmp_path):
    import zipfile

    from training.setup_llama_cpp import safe_extract

    zpath = tmp_path / "x.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("build/bin/llama-quantize.exe", b"exe")
        z.writestr("../../evil.dll", b"x")
    with zipfile.ZipFile(zpath) as z:
        safe_extract(z, tmp_path / "bin")
    assert sorted(p.name for p in (tmp_path / "bin").iterdir()) == ["evil.dll", "llama-quantize.exe"]
    assert not (tmp_path.parent / "evil.dll").exists()


def test_tools_live_in_the_data_folder(monkeypatch, tmp_path):
    from app.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    assert service.train_python({}).parent.parent == tmp_path / ".venv-train"
    assert service.llama_cpp_dir() is None  # not set up
    # web and desktop: the same place
    monkeypatch.setenv("LLS_DESKTOP", "1")
    assert service.venv_dir() == tmp_path / ".venv-train" and service.llama_cpp_folder() == tmp_path / ".llama.cpp"


def test_base_model_list(client):
    models = client.get("/api/training/base-models").json()
    repos = [m["repo"] for m in models]
    assert repos[0] == "unsloth/Qwen2.5-0.5B-Instruct" and len(repos) == len(set(repos)) >= 8
    assert all({"repo", "params_b", "license", "answers_only"} <= m.keys() for m in models)
    from app.services import training_catalog

    assert training_catalog.responses_only("someone/custom-model") is None  # unknown family: whole text
    assert training_catalog.responses_only("unsloth/gemma-3-1b-it")["response_part"] == "<start_of_turn>model" + chr(10)


@respx.mock
def test_a_new_run_can_start_from_a_finished_runs_adapter(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").respond(json={"models": []})
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "lora_r": 32})
    assert _wait(client)["status"] == "finished"
    # the same base model only, and a finished run with an adapter
    other = client.post(
        f"/api/myai/{ai['id']}/train", json={**BODY, "base_model": "unsloth/gemma-3-1b-it", "from_run": "run-001"}
    )
    assert (
        other.json()["error"]["code"] == "TRAINING_FROM_RUN_INVALID"
        and other.json()["error"]["params"]["reason"] == "other_base"
    )
    assert (
        client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "from_run": "run-009"}).json()["error"]["params"][
            "reason"
        ]
        == "no_adapter"
    )
    assert (
        client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "from_run": "../x"}).json()["error"]["code"]
        == "TRAINING_INVALID"
    )
    job = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "from_run": "run-001", "lora_r": 8}).json()
    assert job["run"] == "run-002"
    assert _wait(client)["status"] == "finished"
    cfg = json.loads((Path(ai["folder"]) / "training/run-002/config.json").read_text())
    assert cfg["init_adapter"] == "training/run-001/adapter" and cfg["from_run"] == "run-001"
    assert cfg["lora_r"] == 32  # the adapter's rank, not the form's
    runs = {r["run"]: r for r in client.get(f"/api/myai/{ai['id']}/runs").json()}
    assert runs["run-002"]["from_run"] == "run-001" and runs["run-001"]["adapter"] is True

    # one of run-001's saved checkpoints: listed with its validation loss, and a run can start there
    ckpt = Path(ai["folder"]) / "training/run-001/checkpoints/checkpoint-2"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_config.json").write_text('{"r": 32, "lora_alpha": 32}')
    job_file = Path(ai["folder"]) / "training/run-001/job.json"
    job_json = json.loads(job_file.read_text())
    history = [{"step": 2, "eval_loss": 0.9}, {"step": 2, "eval_loss": 0.8}]  # the second: the final repeat
    job_file.write_text(json.dumps({**job_json, "history": history}))
    listed = client.get(f"/api/myai/{ai['id']}/runs/run-001/checkpoints").json()
    assert listed == [{"step": 2, "bytes": listed[0]["bytes"], "eval_loss": 0.9, "best": True, "adapter": True}]
    missing = client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "from_run": "run-001", "from_step": 9}).json()
    assert missing["error"]["params"]["reason"] == "no_checkpoint"
    assert client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "from_step": 2}).json()["error"]["code"] == (
        "TRAINING_INVALID"
    )  # a checkpoint of which run?
    client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "from_run": "run-001", "from_step": 2})
    assert _wait(client)["status"] == "finished"
    cfg = json.loads((Path(ai["folder"]) / "training/run-003/config.json").read_text())
    assert cfg["init_adapter"] == "training/run-001/checkpoints/checkpoint-2" and cfg["from_step"] == 2


@respx.mock
def test_unloading_before_training_also_stops_the_apps_voice_engine_and_whisper(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").respond(json={"models": []})
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    respx.get("http://localhost:11434/api/ps").respond(json={"models": []})
    stopped = []
    client.app.state.voice_engines.shutdown = lambda: stopped.append("voice")
    client.app.state.whisper.unload = lambda: stopped.append("whisper")
    client.app.state.llama.stop = lambda: stopped.append("llama")
    client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "unload_models": True})
    _wait(client)
    # before training, and again before the export (it needs the whole model on the GPU)
    assert stopped == ["voice", "llama", "whisper"] * 2


def test_risks_are_shown_and_must_be_confirmed(client, fake_env):
    ai = _ai_with_data(client)  # three conversations
    body = {k: v for k, v in BODY.items() if k != "confirm_risks"}
    check = client.post(f"/api/myai/{ai['id']}/train/check", json=body).json()
    assert check["records"] == 3 and "FEW_RECORDS" in {r["code"] for r in check["risks"]}
    refused = client.post(f"/api/myai/{ai['id']}/train", json=body).json()["error"]
    assert refused["code"] == "TRAINING_RISKS_UNCONFIRMED" and "FEW_RECORDS" in refused["params"]["codes"]
    # with too few conversations for a validation part a run never starts, not even "anyway"
    client.delete(f"/api/myai/{ai['id']}/dataset/files/collected.jsonl")
    msgs = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    client.post(f"/api/myai/{ai['id']}/dataset/records", json=msgs)
    check = client.post(f"/api/myai/{ai['id']}/train/check", json=body).json()
    assert {"FEW_RECORDS", "NO_VALIDATION"} <= {r["code"] for r in check["risks"]}
    blind = client.post(f"/api/myai/{ai['id']}/train", json=BODY).json()["error"]
    assert blind["code"] == "TRAINING_NO_VALIDATION" and blind["params"]["records"] == 1
    # the thresholds are settings
    assert client.patch("/api/settings", json={"training.min_records": 10}).status_code == 200
    assert client.patch("/api/settings", json={"training.min_records": 7}).json()["error"]["code"] == "INVALID_SETTING"


@respx.mock
def test_a_run_with_near_zero_loss_is_flagged_as_memorized(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    _wait(client)
    result = Path(ai["folder"]) / "training/run-001/result.json"
    data = json.loads(result.read_text())
    result.write_text(json.dumps({**data, "metrics": {"train_loss": 0.002}}))
    run = client.get(f"/api/myai/{ai['id']}/runs").json()[0]
    assert run["memorized"] is True and run["evaluated"] in (False, None)
    assert client.get("/api/training").json()["memorized_loss"] == 0.05


def test_llama_cpp_setup_uses_the_pinned_release_and_the_engine_files(tmp_path, monkeypatch):
    from app.llama_release import ENGINE
    from training import setup_llama_cpp as setup

    # the built-in engine's files are copied: no download
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "llama-quantize.exe").write_bytes(b"exe")
    (engine / "ggml.dll").write_bytes(b"dll")
    assert setup.from_engine(engine, tmp_path / "a" / "bin") is True
    assert sorted(p.name for p in (tmp_path / "a" / "bin").iterdir()) == ["ggml.dll", "llama-quantize.exe"]
    assert setup.from_engine(None, tmp_path / "b" / "bin") is False

    # a download that is not the published file is refused and nothing is kept
    class Body:
        def __init__(self):
            self.chunks = [b"not the release"]

        def read(self, n):
            return self.chunks.pop() if self.chunks else b""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    seen = []
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda url, timeout: seen.append(url) or Body())
    import pytest

    with pytest.raises(SystemExit):
        setup.from_release(tmp_path / "c" / "bin")
    assert seen == [ENGINE["url"]] and not (tmp_path / "c" / "bin").exists()

    # the source is cloned at the same tag
    runs = []
    monkeypatch.setattr(setup.shutil, "which", lambda name: "git")
    monkeypatch.setattr(setup.subprocess, "run", lambda args, check: runs.append(args))
    setup.clone(tmp_path / "src")
    assert runs[0][runs[0].index("--branch") + 1] == ENGINE["tag"]


@respx.mock
def test_a_run_whose_export_failed_is_exported_again_without_training(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    assert _wait(client)["status"] == "finished"
    folder = Path(ai["folder"])
    url = f"/api/myai/{ai['id']}/runs/run-001/export"
    assert client.post(url).json()["error"]["code"] == "TRAINING_EXPORT_NOT_NEEDED"  # already exported
    # as if the export had failed: no version, and training must not run again
    import shutil

    shutil.rmtree(folder / "versions" / "run-001")
    (folder / "training/run-001/adapter/adapter_config.json").write_text('{"r": 16, "lora_alpha": 16}')
    trained_at = (folder / "training/run-001/result.json").stat().st_mtime_ns
    respx.get("http://localhost:11434/api/ps").respond(json={"models": []})  # the GPU is freed first
    job = client.post(url).json()
    assert job["run"] == "run-001" and len(job["history"]) == 3  # the run's loss history is kept
    done = _wait(client)
    assert done["status"] == "finished" and done["registered"] is True, done
    assert (folder / "training/run-001/result.json").stat().st_mtime_ns == trained_at
    runs = client.get(f"/api/myai/{ai['id']}/runs").json()
    assert runs[0]["exported"] and runs[0]["status"] == "finished"
    assert client.post(f"/api/myai/{ai['id']}/runs/..%5Cx/export").status_code in (400, 404)


def test_the_watchdog_stops_a_run_and_says_why(client, fake_env, monkeypatch):
    monkeypatch.setenv("FAKE_AUTO_STOP", "1")
    ai = _ai_with_data(client)
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    done = _wait(client)
    assert done["status"] == "stopped" and done["auto_stop"] == {"reason": "grad_spike", "value": 42.0, "step": 2}
    run = client.get(f"/api/myai/{ai['id']}/runs").json()[0]
    assert run["auto_stop"]["reason"] == "grad_spike"


def test_the_graphics_card_watch_stops_a_hot_or_full_card(monkeypatch, tmp_path):
    from training.common import Watchdog

    w = Watchdog()
    assert all(w.check({"loss": 1.0, "grad_norm": 1.0}) is None for _ in range(10))
    assert w.check({"loss": 1.0, "grad_norm": 5.0}) is None
    assert w.check({"loss": 1.0, "grad_norm": 30.0}) == ("grad_spike", 30.0)
    assert w.check({"loss": float("nan")})[0] == "nan_loss"
    # an fp16 overflow skips one update (grad_norm nan, loss fine): only a few in a row stop it
    w = Watchdog()
    assert w.check({"loss": 2.6, "grad_norm": float("nan")}) is None
    assert w.check({"loss": 2.5, "grad_norm": 1.2}) is None
    assert w.check({"loss": 2.5, "grad_norm": float("inf")}) is None
    assert w.check({"loss": 2.5, "grad_norm": float("nan")}) is None
    assert w.check({"loss": 2.5, "grad_norm": float("nan")})[0] == "nan_loss"

    manager = service.TrainingManager()
    monkeypatch.setattr(service, "HOT_SECONDS", 0)
    monkeypatch.setattr(service, "_vram_total", lambda: 4e9)
    stop = tmp_path / "STOP"
    manager._stop_file = stop
    job = service.TrainJob(ai_id="a", ai_name="A", run="run-001", stage="train", step=7)
    manager._watch_gpu(job, {"gpu_temp": 70, "vram_used": 3.9e9})  # full once: not yet
    assert job.status == "running" and not stop.exists()
    manager._watch_gpu(job, {"gpu_temp": 70, "vram_used": 3.95e9})
    assert job.status == "stopping" and job.auto_stop == {"reason": "vram_full", "value": 98.8, "step": 7}
    assert stop.read_text() == "vram_full"
    job2 = service.TrainJob(ai_id="a", ai_name="A", run="run-002", stage="train", step=3)
    manager._full_reads = 0
    manager._watch_gpu(job2, {"gpu_temp": 90, "vram_used": 1e9})
    assert job2.auto_stop["reason"] == "gpu_hot"
    manager.limits = {"gpu_temp": 0, "vram_pct": 0}  # off
    job3 = service.TrainJob(ai_id="a", ai_name="A", run="run-003", stage="train")
    manager._watch_gpu(job3, {"gpu_temp": 99, "vram_used": 4e9})
    assert job3.status == "running"


def test_stop_at_the_next_checkpoint_lets_the_run_reach_it(client, fake_env):
    ai = _ai_with_data(client)
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    cfg = Path(ai["folder"]) / "training/run-001/config.json"
    end = time.time() + 10
    while not cfg.exists() and time.time() < end:
        time.sleep(0.02)
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "_sleep": 0.4}))
    _wait(client, until=("running",))
    job = client.post("/api/training/stop", params={"at_checkpoint": True}).json()["job"]
    assert job["stop_at_checkpoint"] is True and job["status"] == "running"  # it goes on to the checkpoint
    done = _wait(client)
    assert done["status"] == "stopped" and done["checkpoints"] == [2]


def test_a_runs_answers_at_each_checkpoint_are_listed(client, fake_env):
    ai = _ai_with_data(client)
    run_dir = Path(ai["folder"]) / "training/run-001"
    run_dir.mkdir(parents=True)
    rows = [{"step": 25, "answers": [{"prompt": "ສະບາຍດີ", "answer": "สวัสดี"}]}, {"step": 50, "answers": []}]
    (run_dir / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    assert client.get(f"/api/myai/{ai['id']}/runs/run-001/samples").json() == rows
    assert client.get(f"/api/myai/{ai['id']}/runs/run-002/samples").json() == []


@respx.mock
def test_two_base_models_are_trained_one_after_the_other_to_compare(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").respond(json={"models": []})
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    body = {"train": BODY, "others": ["unsloth/gemma-3-1b-it"]}
    job = client.post(f"/api/myai/{ai['id']}/train/compare", json=body).json()
    assert job["run"] == "run-001" and job["queued"] == ["unsloth/gemma-3-1b-it"]
    end = time.time() + 30
    runs: list = []
    while time.time() < end:
        runs = client.get(f"/api/myai/{ai['id']}/runs").json()
        if len(runs) == 2 and all(r["status"] == "finished" for r in runs):
            break
        time.sleep(0.1)
    by_run = {r["run"]: r for r in runs}
    assert by_run["run-001"]["base_model"] == BODY["base_model"]
    assert by_run["run-002"]["base_model"] == "unsloth/gemma-3-1b-it"
    assert by_run["run-001"]["compare_group"] == by_run["run-002"]["compare_group"] is not None
    # the same base twice, or DPO: refused
    same = {"train": BODY, "others": [BODY["base_model"]]}
    assert client.post(f"/api/myai/{ai['id']}/train/compare", json=same).json()["error"]["code"] == "TRAINING_INVALID"


def test_stopping_a_compared_run_by_hand_drops_the_runs_waiting():
    manager = service.TrainingManager()
    started: list[int] = []
    manager.queue = [lambda: started.append(1), lambda: started.append(2)]
    job = service.TrainJob(ai_id="a", ai_name="A", run="run-001", status="failed")
    manager._next(job)  # a failed run (say, too big for the card): the next base still runs
    assert started == [1] and len(manager.queue) == 1
    manager._next(service.TrainJob(ai_id="a", ai_name="A", run="run-002", status="stopped"))
    assert started == [1] and manager.queue == []


def test_a_locked_split_is_passed_to_prepare_and_can_be_unlocked(client, fake_env, no_model_apps):
    ai = _ai_with_data(client)
    client.post(f"/api/myai/{ai['id']}/train", json={**BODY, "lock_split": True})
    _wait(client)
    args = json.loads((Path(ai["folder"]) / "datasets/prepare-args.json").read_text())
    assert args[args.index("--keep") + 1].endswith("locked_split.json")
    lock = Path(ai["folder"]) / "datasets/locked_split.json"
    lock.write_text(json.dumps({"val": ["a"], "test": ["b", "c"]}))
    assert client.get(f"/api/myai/{ai['id']}/dataset").json()["locked"] == {"val": 1, "test": 2}
    assert client.delete(f"/api/myai/{ai['id']}/dataset/lock").json()["locked"] is None and not lock.exists()


@respx.mock
def test_a_setting_tried_at_other_values_one_run_after_another(client, fake_env):
    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").respond(json={"models": []})
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    train = {**BODY, "max_steps": -1, "epochs": 1}
    sweep = {"train": train, "setting": "epochs", "values": [2, 3]}
    job = client.post(f"/api/myai/{ai['id']}/train/sweep", json=sweep).json()
    assert job["queued"] == ["epochs=2.0", "epochs=3.0"]
    end = time.time() + 40
    runs: list = []
    while time.time() < end:
        runs = client.get(f"/api/myai/{ai['id']}/runs").json()
        if len(runs) == 3 and all(r["status"] == "finished" for r in runs):
            break
        time.sleep(0.1)
    assert sorted(r["config"]["epochs"] for r in runs) == [1, 2, 3]
    assert len({r["compare_group"] for r in runs}) == 1
    bad = {"train": train, "setting": "learning_rate", "values": [5]}
    assert client.post(f"/api/myai/{ai['id']}/train/sweep", json=bad).json()["error"]["code"] == "TRAINING_INVALID"


def test_file_weights_are_kept_and_given_to_prepare(client, fake_env, no_model_apps):
    ai = _ai_with_data(client)
    url = f"/api/myai/{ai['id']}/dataset/weights"
    summary = client.put(url, json={"file": "collected.jsonl", "times": 3}).json()
    assert summary["files"][0]["weight"] == 3
    assert client.put(url, json={"file": "../x", "times": 2}).json()["error"]["code"] == "DATASET_INVALID"
    client.post(f"/api/myai/{ai['id']}/train", json=BODY)
    _wait(client)
    args = json.loads((Path(ai["folder"]) / "datasets/prepare-args.json").read_text())
    assert args[args.index("--weight") + 1] == "collected.jsonl=3"
    assert client.put(url, json={"file": "collected.jsonl", "times": 1}).json()["files"][0]["weight"] == 1


def test_token_lengths_with_the_base_models_tokenizer(client, fake_env):
    ai = _ai_with_data(client)
    url = f"/api/myai/{ai['id']}/dataset/tokens"
    out = client.post(url, json={"base_model": "unsloth/Qwen3-1.7B", "max_seq_length": 512}).json()
    assert out["over"] == 1 and out["max_length"] == 512 and out["p95"] == 700
    missing = client.post(url, json={"base_model": "unsloth/not-downloaded"}).json()["error"]["code"]
    assert missing == "TOKENIZER_MISSING"
    assert client.post(url, json={"base_model": "../x"}).json()["error"]["code"] == "TRAINING_INVALID"


@respx.mock
def test_a_scheduled_run_starts_at_its_time_and_is_missed_when_too_late(client, fake_env):
    from datetime import UTC, datetime, timedelta

    from app.routers import training_schedule

    ai = _ai_with_data(client)
    respx.get("http://localhost:1234/api/v1/models").mock(side_effect=lambda req: _lmstudio(ai))
    url = f"/api/myai/{ai['id']}/train/schedule"
    at = datetime.now(UTC) + timedelta(hours=1)
    # its risks are checked now; a time in the past, too far ahead or without a zone is refused
    r = client.put(url, json={"train": BODY | {"confirm_risks": False}, "at": at.isoformat()})
    assert r.json()["error"]["code"] == "TRAINING_RISKS_UNCONFIRMED"
    for bad in (datetime.now(UTC) - timedelta(minutes=1), at + timedelta(days=8)):
        assert (
            client.put(url, json={"train": BODY, "at": bad.isoformat()}).json()["error"]["code"] == "TRAINING_INVALID"
        )
    naive = client.put(url, json={"train": BODY, "at": at.replace(tzinfo=None).isoformat()})
    assert naive.json()["error"]["code"] == "TRAINING_INVALID"

    s = client.put(url, json={"train": BODY, "at": at.isoformat()}).json()["schedule"]
    assert (s["status"], s["ai_name"]) == ("waiting", "Lao")
    assert client.get("/api/training/schedule").json()["schedule"]["at"] == s["at"]
    app = client.app
    assert client.portal.call(training_schedule.run_once, app, at - timedelta(minutes=1)) is None  # not yet
    started = client.portal.call(training_schedule.run_once, app, at + timedelta(minutes=1))
    assert (started["status"], started["run"]) == ("started", "run-001")
    assert _wait(client)["status"] == "finished"

    # the app was closed at that time: never started by surprise later
    client.put(url, json={"train": BODY, "at": at.isoformat()})
    assert client.portal.call(training_schedule.run_once, app, at + timedelta(hours=2))["status"] == "missed"
    assert client.get("/api/training").json()["job"]["run"] == "run-001"
    assert client.delete("/api/training/schedule").json() == {"schedule": None}
    assert client.get("/api/training/schedule").json() == {"schedule": None}
