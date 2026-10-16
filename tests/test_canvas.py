"""Canvas (PHASE12.md item 96)."""

import json

import respx

from app.routers import canvas
from tests.test_knowledge import OLLAMA, ollama_reply


def _chat(client):
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "a:1b"})
    return chat["id"]


def test_versions_are_kept_and_an_unchanged_save_adds_none(client):
    chat_id = _chat(client)
    c = client.post(
        "/api/canvases", json={"chat_id": chat_id, "title": "page", "language": "HTML", "text": "<h1>a</h1>"}
    ).json()
    assert c["language"] == "html" and [v["text"] for v in c["versions"]] == ["<h1>a</h1>"]
    c = client.post(f"/api/canvases/{c['id']}/versions", json={"text": "<h1>b</h1>", "note": "mine"}).json()
    c = client.post(f"/api/canvases/{c['id']}/versions", json={"text": "<h1>b</h1>"}).json()
    assert [v["note"] for v in c["versions"]] == ["", "mine"]
    assert [x["id"] for x in client.get(f"/api/chats/{chat_id}/canvases").json()] == [c["id"]]
    client.delete(f"/api/chats/{chat_id}")
    assert client.get(f"/api/canvases/{c['id']}").status_code == 404  # goes with its chat


@respx.mock
def test_ask_ai_writes_the_next_version_from_the_current_one(client):
    route = respx.post(f"{OLLAMA}/api/chat").mock(
        return_value=ollama_reply("```python\nprint('hi')\nprint('bye')\n```")
    )
    chat_id = _chat(client)
    c = client.post(
        "/api/canvases", json={"chat_id": chat_id, "title": "code", "language": "python", "text": "print('hi')"}
    ).json()
    c = client.post(f"/api/canvases/{c['id']}/revise", json={"instruction": "also say bye"}).json()
    assert c["versions"][-1] == {**c["versions"][-1], "text": "print('hi')\nprint('bye')", "note": "also say bye"}
    sent = json.loads(route.calls[0].request.content)["messages"]
    assert "whole new version" in sent[0]["content"] and "```python\nprint('hi')\n```" in sent[1]["content"]


def test_markdown_keeps_its_own_fences():
    assert canvas.unfence("<think>x</think>```md\n# A\n```", "md") == "```md\n# A\n```"
    assert canvas.unfence("```\nplain\n```", "") == "plain"
    assert canvas.unfence("just text", "python") == "just text"
