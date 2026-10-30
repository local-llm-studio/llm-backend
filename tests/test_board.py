"""Training board: every run of every AI in one list, each run's chart history (saved, or live
while it trains), and the time and graphics-card readings kept with each training point."""

import json
from pathlib import Path
from types import SimpleNamespace

from app.services import training as service
from tests.test_myai import _create


def _run(ai: dict, run: str, history: list[dict], result: dict | None = None) -> None:
    folder = Path(ai["folder"]) / "training" / run
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"base_model": "unsloth/gemma-3-1b-it", "epochs": 2}), "utf-8")
    (folder / "job.json").write_text(json.dumps({"status": "finished", "history": history}), "utf-8")
    if result:
        (folder / "result.json").write_text(json.dumps(result), "utf-8")


def test_the_board_lists_every_run_of_every_ai(client):
    eco, lao = _create(client, name="Eco"), _create(client, name="Lao helper")
    _run(eco, "run-001", [], {"status": "finished", "metrics": {"train_loss": 1.2}})
    _run(eco, "run-002", [])
    _run(lao, "run-001", [])
    runs = client.get("/api/board/runs").json()
    assert sorted((r["ai_name"], r["run"]) for r in runs) == [
        ("Eco", "run-001"),
        ("Eco", "run-002"),
        ("Lao helper", "run-001"),
    ]
    first = next(r for r in runs if r["ai_name"] == "Eco" and r["run"] == "run-001")
    assert first["ai_id"] == eco["id"] and first["metrics"] == {"train_loss": 1.2} and first["base_model"]


def test_a_runs_history_comes_from_its_job_file_or_live_from_the_job(client):
    eco = _create(client, name="Eco")
    points = [{"step": 1, "loss": 2.0, "t": 3.5, "vram_used": 2.1e9}, {"step": 1, "eval_loss": 2.2}]
    _run(eco, "run-001", points)
    saved = client.get(f"/api/board/runs/{eco['id']}/run-001/history").json()
    assert saved == {"history": points, "live": False, "log": []}
    client.app.state.training.job = SimpleNamespace(
        ai_id=eco["id"], run="run-001", status="running", history=[{"step": 9, "loss": 1.0}], log=["Unsloth"]
    )
    try:
        live = client.get(f"/api/board/runs/{eco['id']}/run-001/history").json()
    finally:
        client.app.state.training.job = None
    assert live == {"history": [{"step": 9, "loss": 1.0}], "live": True, "log": ["Unsloth"]}
    assert client.get(f"/api/board/runs/{eco['id']}/..%2Fx/history").status_code in (400, 404)
    empty = client.get(f"/api/board/runs/{eco['id']}/run-009/history").json()
    assert empty == {"history": [], "live": False, "log": []}


def test_training_points_keep_the_time_and_the_graphics_card(monkeypatch):
    gpu = {"vram_used": 3.2e9, "gpu_util": 97, "gpu_temp": 71}
    h = service.add_point([], {"step": 4, "loss": 1.5, "elapsed": 12.5, "learning_rate": 2e-4}, gpu)
    assert h == [
        {
            "step": 4,
            "loss": 1.5,
            "learning_rate": 2e-4,
            "t": 12.5,
            "vram_used": 3.2e9,
            "gpu_util": 97.0,
            "gpu_temp": 71.0,
        }
    ]
    # an evaluation point carries only its loss
    assert service.add_point([], {"step": 5, "eval_loss": 1.4, "elapsed": 13.0}, gpu) == [{"step": 5, "eval_loss": 1.4}]
    # the tokens trained on so far, when the trainer counts them
    counted = service.add_point([], {"step": 6, "loss": 1.2, "elapsed": 20.0, "num_input_tokens_seen": 5120})
    assert counted[0]["tokens"] == 5120
    from app import system

    monkeypatch.setattr(
        system,
        "gpu_info",
        lambda: {"status": "ok", "vram_used_bytes": 1, "utilization_percent": 50, "temperature_c": 60},
    )
    assert service.gpu_sample() == {"vram_used": 1, "gpu_util": 50, "gpu_temp": 60}
    monkeypatch.setattr(system, "gpu_info", lambda: {"status": "unavailable"})
    assert service.gpu_sample() is None
    # with the computer's memory and the free space where the AI's files are
    from pathlib import Path

    sample = service.machine_sample(Path("."))
    assert sample["ram_used"] > 0 and sample["disk_free"] > 0 and "gpu_util" not in sample


def test_a_run_without_its_job_file_shows_the_trainers_own_log(client):
    eco = _create(client, name="Eco")
    folder = Path(eco["folder"]) / "training" / "run-003"
    for step, log in (
        (3, [{"step": 1, "loss": 1.4, "epoch": 0.5}]),
        (6, [{"step": 1, "loss": 1.4}, {"step": 6, "loss": 1.0, "grad_norm": 0.9}, {"step": 6, "eval_loss": 1.39}]),
    ):
        cp = folder / "checkpoints" / f"checkpoint-{step}"
        cp.mkdir(parents=True)
        (cp / "trainer_state.json").write_text(json.dumps({"log_history": log}), "utf-8")
    history = client.get(f"/api/board/runs/{eco['id']}/run-003/history").json()["history"]
    assert history == [
        {"step": 1, "loss": 1.4},
        {"step": 6, "loss": 1.0, "grad_norm": 0.9},
        {"step": 6, "eval_loss": 1.39},
    ]


def test_each_run_shows_its_newest_evaluation(client):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import AIProfile, AIVersion, EvalResult, EvalRun, EvalSet, now

    eco = _create(client, name="Eco")
    _run(eco, "run-001", [])
    _run(eco, "run-002", [])
    with Session(get_engine()) as s:
        eval_set = EvalSet(name="Lao questions")
        s.add(eval_set)
        s.commit()
        profile = s.get(AIProfile, eco["id"])
        profile.eval_set_id = eval_set.id
        s.add(profile)
        s.add(
            AIVersion(
                ai_id=eco["id"],
                version=2,
                kind="merged",
                config_json=json.dumps({"run": "run-001", "deploy_model": "my-ai/eco-1"}),
            )
        )
        old = EvalRun(set_id=eval_set.id, status="done", finished_at=now().replace(year=2020))
        new = EvalRun(set_id=eval_set.id, status="done", finished_at=now())
        s.add_all([old, new])
        s.commit()
        s.add(EvalResult(run_id=old.id, model="my-ai/eco-1", manual_rating="bad"))
        for rating, auto in (("good", 0.8), ("good", 0.6), ("bad", None)):
            s.add(EvalResult(run_id=new.id, model="my-ai/eco-1", manual_rating=rating, auto_score=auto))
        s.add(EvalResult(run_id=new.id, model="someone-else", manual_rating="good"))
        s.commit()
    runs = {r["run"]: r for r in client.get("/api/board/runs").json()}
    ev = runs["run-001"]["eval"]
    assert (ev["answers"], ev["good"], ev["ok"], ev["bad"]) == (3, 2, 0, 1) and abs(ev["auto"] - 0.7) < 1e-9
    assert runs["run-002"]["eval"] is None


def test_a_runs_answers_for_the_board(client):
    eco = _create(client, name="Eco")
    _run(eco, "run-001", [{"step": 1, "loss": 0.001}], result={"status": "finished", "metrics": {"train_loss": 0.001}})
    folder = Path(eco["folder"]) / "training/run-001"
    answers = [{"question": "ສະບາຍດີ", "answer": "สวัสดี", "problems": ["wrong_language"], "language": "th"}]
    (folder / "quick-test.json").write_text(json.dumps({"answers": answers}), "utf-8")
    sample = {"step": 25, "answers": [{"prompt": "q", "answer": "a"}]}
    (folder / "samples.jsonl").write_text(json.dumps(sample) + "\n", "utf-8")
    got = client.get(f"/api/board/runs/{eco['id']}/run-001/answers").json()
    assert got["quick"] == answers and got["samples"]["step"] == 25
    run = next(r for r in client.get("/api/board/runs").json() if r["run"] == "run-001")
    assert run["memorized"] is True and run["quick_test"]["total"] == 1
    assert client.get(f"/api/board/runs/{eco['id']}/run-009/answers").json() == {"quick": None, "samples": None}
