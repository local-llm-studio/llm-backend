"""Evaluation suite (Phase 7 item 34)."""

import time

import pytest

from app.errors import AppError
from app.providers.base import Capabilities, ChatEvent, Provider
from app.services import evals as service


class FakeModels(Provider):
    name = "ollama"
    unloaded: list[str] = []
    order: list[str] = []

    def __init__(self):
        super().__init__("http://localhost:11434")

    def capabilities(self):
        return Capabilities(can_unload=True)

    async def stream_chat(self, model, messages, params, tools=None):
        prompt = messages[-1]["content"]
        FakeModels.order.append(model)
        if model == "broken":
            raise AppError("MODEL_NOT_FOUND", 404, provider="ollama", model=model)
        if "Grade" in prompt or "grade an answer" in prompt:
            yield ChatEvent(text="<think>hmm</think>4")
        elif "17 × 23" in prompt:
            yield ChatEvent(text="391" if model == "good" else "I think 400")
        else:
            yield ChatEvent(text=f"{model} says ວຽງຈັນ")
        yield ChatEvent(done=True, completion_tokens=10, tokens_per_sec=25.0)

    async def unload(self, model):
        FakeModels.unloaded.append(model)


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    FakeModels.unloaded, FakeModels.order = [], []
    monkeypatch.setattr(service, "get_provider", lambda name, session: FakeModels())


def wait(client, run_id, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        r = client.get(f"/api/evals/runs/{run_id}").json()
        if r["status"] != "running":
            return r
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_checks():
    checks = service.validate_checks(
        [
            {"type": "contains", "value": "Mekong"},
            {"type": "regex", "value": "กรุงเทพ|bangkok"},
            {"type": "exact", "value": "391"},
        ]
    )
    assert service.run_checks("the mekong river", checks[:1]) == (1.0, [{**checks[0], "passed": True}])
    assert service.run_checks("Bangkok", checks[1:2])[0] == 1.0
    assert service.run_checks("  391 ", checks[2:])[0] == 1.0 and service.run_checks("391.", checks[2:])[0] == 0.0
    assert service.run_checks("x", []) == (None, [])
    for bad in [
        {"type": "regex", "value": "(a+)+$"},
        {"type": "regex", "value": "("},
        {"type": "x", "value": "a"},
        {"type": "contains", "value": ""},
    ]:
        with pytest.raises(AppError):
            service.validate_checks([bad])
    assert service.parse_judge("<think>maybe 2</think> Score: 4") == 4.0 and service.parse_judge("none") is None


def test_starter_set_and_editing(client):
    sets = client.get("/api/evals/sets").json()
    assert len(sets) == 1 and sets[0]["item_count"] == 9
    assert len(client.get("/api/evals/sets").json()) == 1  # created once
    starter = client.get(f"/api/evals/sets/{sets[0]['id']}").json()
    assert {i["language"] for i in starter["items"]} == {"lo", "th", "en"}
    body = {
        "name": "Mine",
        "items": [{"prompt": "What is 17 × 23?", "reference": "391", "checks": [{"type": "exact", "value": "391"}]}],
    }
    s = client.post("/api/evals/sets", json=body).json()
    assert s["items"][0]["checks"] == [{"type": "exact", "value": "391"}]
    bad = {"name": "x", "items": [{"prompt": "p", "checks": [{"type": "regex", "value": "(a*)*b"}]}]}
    assert client.post("/api/evals/sets", json=bad).json()["error"] == {
        "code": "INVALID_CHECK",
        "params": {"reason": "slow_pattern"},
    }
    assert client.delete(f"/api/evals/sets/{s['id']}").json() == {"deleted": s["id"]}


def test_run_models_one_at_a_time_with_scores(client):
    body = {
        "name": "Math",
        "items": [
            {"prompt": "What is 17 × 23?", "reference": "391", "checks": [{"type": "exact", "value": "391"}]},
            {"prompt": "Capital of Laos?", "reference": "ວຽງຈັນ", "checks": [{"type": "contains", "value": "ວຽງຈັນ"}]},
        ],
    }
    s = client.post("/api/evals/sets", json=body).json()
    run = client.post(
        "/api/evals/runs",
        json={
            "set_id": s["id"],
            "targets": [{"provider": "ollama", "model": "good"}, {"provider": "ollama", "model": "weak"}],
            "judge": {"provider": "ollama", "model": "judge"},
        },
    ).json()
    done = wait(client, run["id"])
    assert done["status"] == "done"
    # One model at a time, each unloaded before the next.
    assert FakeModels.order[:4] == ["good", "good", "weak", "weak"] and FakeModels.unloaded[:2] == ["good", "weak"]
    by = {(r["model"], r["prompt"][:7]): r for r in done["results"]}
    assert by[("good", "What is")]["auto_score"] == 1.0 and by[("weak", "What is")]["auto_score"] == 0.0
    assert by[("good", "What is")]["tokens_per_sec"] == 25.0 and by[("good", "What is")]["latency_ms"] is not None
    assert all(r["judge_score"] == 4.0 for r in done["results"])  # the judge's hint, stored separately
    assert all(r["manual_rating"] is None for r in done["results"])

    rid = by[("weak", "What is")]["id"]
    r = client.put(f"/api/evals/results/{rid}", json={"manual_rating": "bad", "notes": "wrong"}).json()
    assert (r["manual_rating"], r["notes"]) == ("bad", "wrong")
    assert (
        client.put(f"/api/evals/results/{rid}", json={"manual_rating": "great"}).json()["error"]["code"]
        == "INVALID_PARAM"
    )

    summary = client.get(f"/api/evals/sets/{s['id']}/summary").json()
    weak = next(x for x in summary if x["model"] == "weak")
    assert (weak["answers"], weak["bad"], weak["avg_auto"], weak["avg_judge"]) == (2, 1, 0.5, 4.0)
    csv = client.get(f"/api/evals/runs/{run['id']}/export").json()["content"]
    assert "judge_score_unreliable" in csv.splitlines()[0] and "I think 400" in csv


def test_errors_are_recorded_and_runs_can_be_cancelled(client):
    s = client.post("/api/evals/sets", json={"name": "x", "items": [{"prompt": "hi"}]}).json()
    run = client.post(
        "/api/evals/runs", json={"set_id": s["id"], "targets": [{"provider": "ollama", "model": "broken"}]}
    ).json()
    done = wait(client, run["id"])
    assert done["status"] == "done" and done["results"][0]["error_code"] == "MODEL_NOT_FOUND"
    empty = client.post("/api/evals/sets", json={"name": "empty", "items": []}).json()
    r = client.post("/api/evals/runs", json={"set_id": empty["id"], "targets": [{"provider": "ollama", "model": "m"}]})
    assert r.json()["error"]["code"] == "EVAL_SET_EMPTY"
    r = client.post("/api/evals/runs", json={"set_id": s["id"], "targets": [{"provider": "openai", "model": "m"}]})
    assert r.json()["error"]["code"] == "UNKNOWN_PROVIDER"
    assert client.delete(f"/api/evals/runs/{run['id']}").json() == {"deleted": run["id"]}
