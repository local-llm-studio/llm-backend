"""Deep research in a chat (PHASE11.md item 84)."""

import json

import pytest
import respx

from app.agent import builtin
from app.errors import AppError
from app.services import web
from tests.test_knowledge import OLLAMA, ollama_reply, sse_events


class Model:
    """complete(): the plan, then notes per page (NOTHING for pages that do not help)."""

    def __init__(self, plan="1. cat clinic Vientiane\n- spay price Laos\ncat clinic Vientiane"):
        self.plan, self.calls = plan, []

    async def complete(self, model, messages, max_tokens=None, think=None):
        self.calls.append(messages)
        if "plan a web research" in messages[0]["content"]:
            return self.plan
        return "NOTHING" if "forum" in messages[1]["content"] else "Clinic open 9-5, spay 300,000 kip"


RESULTS = {
    "cat clinic Vientiane": [{"title": "Vet", "url": "https://vet.example.la/", "snippet": "vet page"}],
    "spay price Laos": [
        {"title": "Vet again", "url": "https://vet.example.la/", "snippet": "vet page"},
        {"title": "Forum", "url": "https://forum.example.org/", "snippet": "forum talk"},
    ],
}


@pytest.fixture
def searches(monkeypatch):
    asked = []

    async def page(q):
        asked.append(q)
        if q not in RESULTS:
            raise AppError("WEB_SEARCH_FAILED", reason="search_http", http=202)
        return q

    async def text(url):
        return f"text of {url}"

    monkeypatch.setattr(builtin, "_results_page", page)
    monkeypatch.setattr(builtin, "search_results", lambda q: RESULTS[q])
    monkeypatch.setattr(web, "fetch_text", text)
    return asked


async def test_research_plans_searches_reads_pages_and_keeps_useful_notes(searches):
    steps = []

    async def progress(step, **data):
        steps.append((step, data))

    items = await web.research(Model(), "m", "Where to spay a cat in Vientiane?", 2, progress, lambda: False)
    assert searches == ["cat clinic Vientiane", "spay price Laos"]  # numbering and repeats removed
    assert [s for s, _ in steps] == ["plan", "search", "search", "read", "read"]
    assert items == [
        {
            "n": 2,
            "kind": "web",
            "name": "Vet",
            "url": "https://vet.example.la/",
            "part": 0,
            "score": 0,
            "document_id": "https://vet.example.la/",
            "text": "Clinic open 9-5, spay 300,000 kip",
        }
    ]  # the forum page had nothing useful


async def test_one_failed_search_does_not_end_the_research(searches):
    async def progress(step, **data):
        pass

    model = Model(plan="unknown query\ncat clinic Vientiane")
    items = await web.research(model, "m", "q", 1, progress, lambda: False)
    assert [i["url"] for i in items] == ["https://vet.example.la/"]
    with pytest.raises(AppError) as e:
        await web.research(Model(plan="unknown query"), "m", "q", 1, progress, lambda: False)
    assert e.value.params["reason"] == "search_nothing"


async def test_stop_ends_the_research_between_steps(searches):
    async def progress(step, **data):
        pass

    with pytest.raises(web.Stopped):
        await web.research(Model(), "m", "q", 1, progress, lambda: True)
    assert searches == []  # stopped right after the plan


def test_research_needs_web_search_on(client):
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "a:1b"})
    r = client.post(f"/api/chats/{chat['id']}/messages", json={"content": "x", "research": True})
    assert r.status_code == 409 and r.json()["error"]["code"] == "WEB_SEARCH_OFF"


@respx.mock
def test_a_research_answer_gets_progress_sources_and_the_report_instruction(client, monkeypatch):
    async def fake_research(provider, model, question, first_n, progress, stopped, pages=8):
        await progress("plan")
        await progress("search", query="cat clinic Vientiane", n=1, total=1)
        await progress("read", title="Vet", n=1, total=1)
        return [
            {
                "n": first_n,
                "kind": "web",
                "name": "Vet",
                "url": "https://vet.example.la/",
                "text": "notes",
                "part": 0,
                "document_id": "https://vet.example.la/",
                "score": 0,
            }
        ]

    monkeypatch.setattr(web, "research", fake_research)
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("# Report\nSee [1]."))
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "a:1b", "use_web": True})
    events = sse_events(client.post(f"{url}/messages", json={"content": "cats?", "research": True}).text)
    steps = [d["step"] for e, d in events if e == "researching"]
    assert steps == ["plan", "search", "read"]
    start = next(d for e, d in events if e == "start")
    assert start["assistant_message"]["sources"]["research"] is True
    system = json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    assert '<web_page n="1"' in system and "This is a research request" in system
    assert events[-1][0] == "done"


@respx.mock
def test_stop_during_research_writes_no_answer(client, monkeypatch):
    async def stopped_research(provider, model, question, first_n, progress, stopped, pages=8):
        raise web.Stopped

    monkeypatch.setattr(web, "research", stopped_research)
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("never"))
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "a:1b", "use_web": True})
    events = sse_events(client.post(f"{url}/messages", json={"content": "cats?", "research": True}).text)
    assert events[-1][0] == "done" and events[-1][1]["message"]["status"] == "stopped"
    assert not route.called


async def test_a_report_reads_as_many_pages_as_set(searches):
    steps = []

    async def progress(step, **data):
        steps.append(step)

    await web.research(Model(), "m", "q", 1, progress, lambda: False, pages=1)
    assert steps.count("read") == 1  # two pages were found; one was asked for


def test_the_page_settings_reach_the_search(client, monkeypatch):
    seen: list[int] = []

    async def query(provider, model, question):
        return "cat clinic"

    async def pages(q, first_n, pages=web.PAGES):
        seen.append(pages)
        return []

    monkeypatch.setattr(web, "make_query", query)
    monkeypatch.setattr(web, "search_pages", pages)
    assert client.patch("/api/settings", json={"web.pages": 7}).status_code == 400  # only 3, 5, 8, 10
    client.patch("/api/settings", json={"web.pages": 8, "chat.web_search": True})
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "a:1b", "use_web": True})
    client.post(f"{url}/messages", json={"content": "cat clinic?"})
    assert seen == [8]
