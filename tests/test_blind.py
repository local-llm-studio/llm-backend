"""Blind human rating (Phase 16 item 132): hidden A/B pairs, votes, reveal, win rates, agreement."""

import pytest

from app.models import BlindSession, BlindVote, EvalResult
from app.services import blind as service
from app.services import evals as eval_service
from tests.test_evals import FakeModels, wait


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    monkeypatch.setattr(eval_service, "get_provider", lambda name, session: FakeModels())


def _run(client, models=("good", "weak", "other")):
    body = {"name": "Blind", "items": [{"prompt": "What is 17 × 23?"}, {"prompt": "Capital of Laos?"}]}
    s = client.post("/api/evals/sets", json=body).json()
    targets = [{"provider": "ollama", "model": m} for m in models]
    run = client.post("/api/evals/runs", json={"set_id": s["id"], "targets": targets}).json()
    assert wait(client, run["id"])["status"] == "done"
    return run["id"]


def _r(id_, model, prompt="q", output="x", error=None):
    return EvalResult(id=id_, run_id="r", item_id=prompt, model=model, provider="ollama", prompt=prompt,
                      output=output, error_code=error)  # fmt: skip


def test_pairs_are_every_two_models_per_question_fixed_by_the_seed():
    results = [_r("1", "a"), _r("2", "b"), _r("3", "c"), _r("4", "a", "q2"), _r("5", "b", "q2", error="X")]
    shown = service.pairs(results, 7)
    # q: a-b, a-c, b-c; q2: b failed, so no pair
    assert len(shown) == 3 and {p["key"] for p in shown} == {"1|2", "1|3", "2|3"}
    assert [(p["key"], p["a"].id) for p in shown] == [(p["key"], p["a"].id) for p in service.pairs(results, 7)]
    sides = {tuple(p["a"].id for p in service.pairs(results, seed)) for seed in range(20)}
    assert len(sides) > 1  # the seed changes the order and the sides


def test_win_rates_and_agreement_count_finished_sessions_only():
    s1, s2, s3 = (BlindSession(id=i, run_id="r", rater=i, seed=1) for i in ("s1", "s2", "s3"))
    s1.finished_at = s2.finished_at = s1.created_at
    votes = [
        BlindVote(session_id="s1", pair_key="k1", model_a="x", model_b="y", choice="a"),
        BlindVote(session_id="s1", pair_key="k2", model_a="y", model_b="x", choice="tie"),
        BlindVote(session_id="s2", pair_key="k1", model_a="y", model_b="x", choice="b"),  # same winner as s1
        BlindVote(session_id="s2", pair_key="k2", model_a="x", model_b="y", choice="b"),  # s1 said tie
        BlindVote(session_id="s3", pair_key="k1", model_a="x", model_b="y", choice="b"),  # not finished
    ]
    out = service.summary([s1, s2, s3], votes)
    assert out["sessions"] == 2 and out["votes"] == 4
    rows = {r["model"]: r for r in out["models"]}
    assert rows["x"] == {"model": "x", "wins": 2, "ties": 1, "losses": 1, "votes": 4, "win_rate": 62.5}
    assert rows["y"]["win_rate"] == 37.5
    assert out["agreement"] == {"pairs": 2, "percent": 50.0}


def test_a_session_hides_the_models_until_it_is_finished(client):
    run_id = _run(client)
    assert client.get(f"/api/evals/runs/{run_id}/blind").json()["pairs"] == 6  # 3 pairs x 2 questions
    st = client.post(f"/api/evals/runs/{run_id}/blind", json={"rater": "Noy"}).json()
    assert st["total"] == 6 and st["done"] == 0 and not st["finished"]
    text = str(st)
    assert "good" not in text.replace(st["next"]["a"], "").replace(st["next"]["b"], "") and "votes" not in st
    assert set(st["next"]) == {"key", "prompt", "a", "b"}
    url = f"/api/evals/blind/{st['id']}/vote"
    assert client.post(url, json={"key": "nope", "choice": "a"}).status_code == 400
    assert client.post(url, json={"key": st["next"]["key"], "choice": "x"}).status_code == 422
    first = st["next"]
    st = client.post(url, json={"key": first["key"], "choice": "a"}).json()
    assert st["done"] == 1 and st["next"]["key"] != first["key"]
    # the same pair voted again replaces the vote
    st = client.post(url, json={"key": first["key"], "choice": "tie"}).json()
    assert st["done"] == 1
    # not counted before it is finished
    assert client.get(f"/api/evals/runs/{run_id}/blind").json()["summary"]["votes"] == 0
    st = client.post(f"/api/evals/blind/{st['id']}/finish").json()
    assert st["finished"] and st["next"] is None and st["votes"][0]["choice"] == "tie"
    assert st["votes"][0]["model_a"].startswith("ollama:")
    assert client.post(url, json={"key": first["key"], "choice": "a"}).status_code == 409
    over = client.get(f"/api/evals/runs/{run_id}/blind").json()
    assert over["summary"]["votes"] == 1 and over["sessions"][0]["rater"] == "Noy"
    csv = client.get(f"/api/evals/runs/{run_id}/blind/export").json()
    assert csv["content"].splitlines()[0].startswith("rater,question,model_a") and "Noy" in csv["content"]
    assert client.delete(f"/api/evals/blind/{st['id']}").json() == {"deleted": st["id"]}
    assert client.get(f"/api/evals/runs/{run_id}/blind").json()["sessions"] == []


def test_a_session_needs_a_finished_run_with_two_models(client):
    run_id = _run(client, models=("good",))
    r = client.post(f"/api/evals/runs/{run_id}/blind", json={"rater": "Noy"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "EVAL_BLIND_NO_PAIRS"
