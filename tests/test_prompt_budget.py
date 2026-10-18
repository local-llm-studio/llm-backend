"""What goes into a prompt, cutting reference text to the context, keep-alive (PHASE13.md 105-107)."""

import json

import respx

from app.services import prompt_budget, web
from tests.test_knowledge import OLLAMA, ollama_reply, sse_events


def _chat(client, **params):
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "a:1b", "system_prompt": "Be brief.", "params": params})
    return url


def test_fit_cuts_each_item_to_a_fair_share_and_drops_stubs():
    items = [{"n": 1, "text": "a" * 2000}, {"n": 2, "text": "b" * 2000}, {"n": 3, "text": "c" * 100}]
    same, cut = prompt_budget.fit(items, None)
    assert same is items and cut is False
    out, cut = prompt_budget.fit(items, 1500)
    assert cut is True and [i["n"] for i in out] == [1, 2]  # the 100-character one is too short to keep
    assert sum(len(i["text"]) for i in out) <= 1500 and out[0]["text"].endswith("[cut to fit the context]")
    assert prompt_budget.fit(items[:1], 5000) == (items[:1], False)


def test_room_keeps_space_for_the_answer():
    assert prompt_budget.room_for_references(None, 100, None) is None
    assert prompt_budget.room_for_references(4096, 0, None) == (int(4096 * 0.85) - 1024) * 2
    assert prompt_budget.room_for_references(4096, 10**6, 256) == 0


@respx.mock
def test_parts_are_kept_with_the_answer(client):
    respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    url = _chat(client)
    events = sse_events(client.post(f"{url}/messages", json={"content": "hello there"}).text)
    info = next(d for e, d in events if e == "start")["assistant_message"]["prompt_parts"]
    assert info["parts"]["system"] == len("Be brief.") and info["parts"]["conversation"] == len("hello there")
    assert info["trimmed"] is False and info["context"] is None
    assert client.get(url).json()["messages"][-1]["prompt_parts"] == info


@respx.mock
def test_web_pages_are_cut_to_fit_a_small_context(client, monkeypatch):
    async def query(provider, model, question):
        return "rice"

    async def pages(q, first_n, pages=3):
        return [
            {
                "n": first_n + i,
                "kind": "web",
                "name": f"p{i}",
                "url": f"https://e.com/{i}",
                "text": "x" * 5000,
                "part": 0,
            }
            for i in range(3)
        ]

    monkeypatch.setattr(web, "make_query", query)
    monkeypatch.setattr(web, "search_pages", pages)
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    url = _chat(client, num_ctx=2048)
    client.patch(url, json={"use_web": True})
    events = sse_events(client.post(f"{url}/messages", json={"content": "rice price?"}).text)
    info = next(d for e, d in events if e == "start")["assistant_message"]["prompt_parts"]
    assert info["trimmed"] is True and info["context"] == 2048
    system = json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    room = prompt_budget.room_for_references(2048, 0, None)
    assert system.count("x") <= room and "[cut to fit the context]" in system
    assert 0 < info["parts"]["web"] <= room + 2000  # the pages' tags and the instruction add a little


@respx.mock
def test_ollama_gets_keep_alive_and_reports_the_load_time(client):
    lines = [
        json.dumps({"message": {"content": "hi"}, "done": False}),
        json.dumps({"done": True, "load_duration": 2_500_000_000}),
    ]
    route = respx.post(f"{OLLAMA}/api/chat").respond(text="\n".join(lines) + "\n")
    url = _chat(client)
    client.post(f"{url}/messages", json={"content": "hi"})
    assert json.loads(route.calls[-1].request.content)["keep_alive"] == "30m"
    assert client.get(url).json()["messages"][-1]["load_ms"] == 2500
    client.patch("/api/settings", json={"providers.ollama.keep_alive": "2h"})
    client.post(f"{url}/messages", json={"content": "hi"})
    assert json.loads(route.calls[-1].request.content)["keep_alive"] == "2h"
    assert client.patch("/api/settings", json={"providers.ollama.keep_alive": "forever"}).status_code == 400


def test_new_chats_think_when_needed_without_memories_and_search_the_web(client):
    # the app's defaults (the test client starts with the old ones)
    client.patch("/api/settings", json={"chat.web_search": True, "chat.think_mode": "auto", "chat.use_memory": False})
    chat = client.post("/api/chats").json()
    assert chat["params"] == {"think": "auto"} and chat["use_memory"] is False and chat["use_web"] is True
    client.patch("/api/settings", json={"chat.think_mode": "on", "chat.use_memory": True})
    chat = client.post("/api/chats").json()
    assert chat["params"] == {} and chat["use_memory"] is True
    client.patch("/api/settings", json={"chat.think_mode": "off"})
    assert client.post("/api/chats").json()["params"] == {"think": "off"}
    assert client.patch("/api/settings", json={"chat.think_mode": "maybe"}).status_code == 400
