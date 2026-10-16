"""Scheduled prompts (PHASE12.md item 98; threat model T-18)."""

import json
from datetime import datetime

import respx

from app.models import Schedule
from app.services import schedules
from tests.test_knowledge import OLLAMA, ollama_reply

LOCAL = datetime.now().astimezone().tzinfo


def at(y, mo, d, h, mi) -> datetime:
    return datetime(y, mo, d, h, mi, tzinfo=LOCAL)


def sched(**kw) -> Schedule:
    base = {"title": "News", "prompt": "Today's news?", "every": "daily", "at_time": "08:00", "provider": "ollama",
            "model": "a:1b", "created_at": at(2026, 10, 1, 0, 0)}  # fmt: skip
    return Schedule(**{**base, **kw})


def test_daily_weekly_and_hourly_slots():
    assert schedules.latest_slot(sched(), at(2026, 10, 17, 9, 30)) == at(2026, 10, 17, 8, 0)
    assert schedules.latest_slot(sched(), at(2026, 10, 17, 7, 0)) == at(2026, 10, 16, 8, 0)
    friday = at(2026, 10, 16, 8, 0)  # 2026-10-16 is a Friday (weekday 4)
    assert schedules.latest_slot(sched(every="weekly", weekday=4), at(2026, 10, 19, 12, 0)) == friday
    assert schedules.latest_slot(sched(every="hourly"), at(2026, 10, 17, 9, 59)) == at(2026, 10, 17, 9, 0)


def test_due_once_per_slot_and_missed_slots_are_not_caught_up():
    s = sched()
    assert schedules.is_due(s, at(2026, 10, 17, 8, 5))
    s.last_run = at(2026, 10, 17, 8, 5)
    assert not schedules.is_due(s, at(2026, 10, 17, 8, 30))  # already ran for this slot
    assert schedules.is_due(s, at(2026, 10, 18, 8, 1))
    assert not schedules.is_due(s, at(2026, 10, 18, 11, 0))  # the PC was off at 8:00: skipped
    assert not schedules.is_due(sched(enabled=False), at(2026, 10, 17, 8, 5))
    assert not schedules.is_due(sched(created_at=at(2026, 10, 17, 8, 30)), at(2026, 10, 17, 8, 40))  # made after


@respx.mock
async def test_a_run_writes_the_answer_into_its_own_chat_without_agent_mode(client):
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("Here is the news."))
    s = client.post(
        "/api/schedules",
        json={"title": "News", "prompt": "Today's news?", "every": "daily", "at_time": "08:00",
              "provider": "ollama", "model": "a:1b", "use_web": False},
    ).json()  # fmt: skip
    error = await schedules.run_one(client.app, s["id"])
    assert error is None
    s = next(x for x in client.get("/api/schedules").json() if x["id"] == s["id"])
    assert s["last_run"] and s["last_error"] is None and s["chat_id"]
    chat = client.get(f"/api/chats/{s['chat_id']}").json()
    assert chat["title"] == "⏰ News" and chat["agent_mode"] is False and chat["use_web"] is False
    assert [m["content"] for m in chat["messages"]] == ["Today's news?", "Here is the news."]
    assert "tools" not in json.loads(route.calls[-1].request.content)
    # the next run goes into the same chat
    await schedules.run_one(client.app, s["id"])
    assert len(client.get(f"/api/chats/{s['chat_id']}").json()["messages"]) == 4


async def test_a_failed_run_is_kept_on_the_schedule(client):
    s = client.post(
        "/api/schedules",
        json={"title": "x", "prompt": "y", "every": "hourly", "provider": "ollama", "model": "a:1b"},
    ).json()
    error = await schedules.run_one(client.app, s["id"])  # no Ollama in tests: unreachable
    assert error and next(x for x in client.get("/api/schedules").json() if x["id"] == s["id"])["last_error"] == error


def test_schedule_fields_are_checked(client):
    ok = {"title": "x", "prompt": "y", "every": "daily", "provider": "ollama", "model": "m"}
    assert client.post("/api/schedules", json={**ok, "every": "minutely"}).status_code == 422
    assert client.post("/api/schedules", json={**ok, "at_time": "25:00"}).status_code == 422
    assert client.post("/api/schedules", json={**ok, "provider": "cloud"}).status_code == 400
    s = client.post("/api/schedules", json=ok).json()
    assert client.put(f"/api/schedules/{s['id']}", json={**ok, "enabled": False}).json()["enabled"] is False
    assert client.delete(f"/api/schedules/{s['id']}").json() == {"deleted": s["id"]}
