"""Follow-up questions under an answer (PHASE12.md item 93)."""

import json

import httpx
import respx

from app.services import followups
from tests.test_knowledge import OLLAMA, ollama_reply


def test_lines_become_at_most_three_questions():
    text = (
        "<think>x</think>\n1. What does it cost?\n- **Is it in Vientiane?**\n\n3) What does it cost?\nok\nWhere?\nMore?"
    )
    assert followups.parse(text) == ["What does it cost?", "Is it in Vientiane?", "Where?"]


@respx.mock
def test_made_once_for_a_finished_answer_and_kept(client):
    respx.post(f"{OLLAMA}/api/show").mock(return_value=httpx.Response(200, json={}))  # helper calls ask think off
    route = respx.post(f"{OLLAMA}/api/chat").mock(
        side_effect=[
            ollama_reply("A 5070 Ti is faster."),
            ollama_reply("How much faster?\nWhich is cheaper?\nPower supply?"),
        ]
    )
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "a:1b"})
    client.post(f"{url}/messages", json={"content": "5070 or Ti?"})
    answer = client.get(url).json()["messages"][-1]
    assert answer["followups"] is None
    r = client.post(f"/api/messages/{answer['id']}/followups").json()
    assert r == {"followups": ["How much faster?", "Which is cheaper?", "Power supply?"]}
    sent = json.loads(route.calls[-1].request.content)["messages"]
    assert "follow-up questions" in sent[0]["content"] and sent[0]["content"].endswith("/no_think")
    assert "5070 or Ti?" in sent[1]["content"] and "faster" in sent[1]["content"]
    # kept: no second call, and the chat shows them
    assert client.post(f"/api/messages/{answer['id']}/followups").json() == r and route.call_count == 2
    assert client.get(url).json()["messages"][-1]["followups"] == r["followups"]


@respx.mock
def test_none_for_questions_or_when_switched_off(client):
    respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("answer"))
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "a:1b"})
    client.post(f"{url}/messages", json={"content": "q"})
    question, answer = client.get(url).json()["messages"][-2:]
    assert client.post(f"/api/messages/{question['id']}/followups").json() == {"followups": []}
    client.patch("/api/settings", json={"chat.followups": False})
    assert client.post(f"/api/messages/{answer['id']}/followups").json() == {"followups": []}
