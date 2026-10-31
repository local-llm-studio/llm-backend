"""Usage stats."""

from datetime import UTC, datetime

from sqlmodel import Session

from app.db import get_engine
from app.models import Chat, Message


def seed():
    with Session(get_engine()) as s:
        chat = Chat(title="t")
        s.add(chat)
        s.flush()
        rows = [
            ("ollama", "a:1b", "complete", 1000, 40.0, 10, 20, datetime(2026, 10, 1, 9, tzinfo=UTC)),
            ("ollama", "a:1b", "complete", 3000, 20.0, 30, 40, datetime(2026, 10, 1, 10, tzinfo=UTC)),
            ("lmstudio", "g", "error", None, None, None, None, datetime(2026, 10, 2, 9, tzinfo=UTC)),
            ("lmstudio", "g", "complete", 500, 80.0, 5, 6, datetime(2026, 10, 3, 9, tzinfo=UTC)),
        ]
        ratings = [1, -1, None, 1]
        for (provider, model, status, ms, tps, pt, ct, at), rating in zip(rows, ratings, strict=True):
            s.add(Message(chat_id=chat.id, role="user", content="q", created_at=at))
            s.add(
                Message(
                    chat_id=chat.id,
                    role="assistant",
                    content="a",
                    provider=provider,
                    model=model,
                    status=status,
                    duration_ms=ms,
                    tokens_per_sec=tps,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    rating=rating,
                    created_at=at,
                )
            )
        s.commit()


def test_stats_per_model_and_day(client):
    seed()
    d = client.get("/api/stats").json()
    a = next(m for m in d["models"] if m["model"] == "a:1b")
    assert (
        a["replies"],
        a["prompt_tokens"],
        a["completion_tokens"],
        a["avg_tokens_per_sec"],
        a["avg_duration_ms"],
    ) == (2, 40, 60, 30.0, 2000.0)
    g = next(m for m in d["models"] if m["model"] == "g")
    assert (g["replies"], g["errors"], g["avg_tokens_per_sec"]) == (2, 1, 80.0)
    assert (a["good"], a["bad"], g["good"], g["bad"]) == (1, 1, 1, 0)
    assert [x["day"] for x in d["days"]] == ["2026-10-01", "2026-10-02", "2026-10-03"]
    assert d["total"]["replies"] == 4 and d["total"]["errors"] == 1
    # Date range: only 2 October.
    d = client.get("/api/stats", params={"date_from": "2026-10-02", "date_to": "2026-10-02"}).json()
    assert d["total"]["replies"] == 1 and d["days"][0]["day"] == "2026-10-02"
    r = client.get("/api/stats", params={"date_from": "2026-10-03", "date_to": "2026-10-01"})
    assert r.json()["error"]["code"] == "INVALID_DATE_RANGE"


def test_export_and_clear(client):
    seed()
    csv = client.get("/api/stats/export").json()["content"].splitlines()
    assert csv[0].startswith("day,provider,model,replies") and any(",a:1b,2," in line for line in csv)
    assert client.delete("/api/stats").json() == {"cleared": 4}
    d = client.get("/api/stats").json()
    assert d["total"]["replies"] == 4 and d["total"]["prompt_tokens"] == 0 and d["total"]["avg_tokens_per_sec"] is None
    assert len(client.get("/api/chats").json()) == 1  # chats stay
