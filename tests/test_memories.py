"""Long-term memory (Phase 7 item 36)."""

import json

import pytest
import respx

from app.services import memory
from tests.test_chats_streaming import OLLAMA, new_chat, parse_sse


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("My password is hunter2", "password"),
        ("ລະຫັດຜ່ານອີເມວຂອງຂ້ອຍແມ່ນ abc", "password"),
        ("รหัสผ่านคือ 1234", "password"),
        ("API key sk-abcdefghijklmnop1234", "key"),
        ("token: 9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c", "key"),
        ("My card 4111 1111 1111 1111", "card_number"),
        ("ID 1-2345-67890-12-3", "id_number"),
        ("me@example.com: S3cret!", "email_password"),
    ],
)
def test_secret_check_flags_obvious_secrets(text, why):
    assert why in memory.looks_secret(text)


@pytest.mark.parametrize("text", ["I live in Vientiane", "ຂ້ອຍເຮັດວຽກຢູ່ບໍລິສັດ", "I prefer short answers in Thai"])
def test_secret_check_lets_ordinary_facts_through(text):
    assert memory.looks_secret(text) == []


def test_extract_proposals():
    text, facts = memory.extract_proposals("Sure!\n\n<remember>The user works in Vientiane.</remember>")
    assert (text, facts) == ("Sure!", ["The user works in Vientiane."])
    text, facts = memory.extract_proposals("A <REMEMBER> x </remember> b <remember>x</remember><remember>cut off")
    assert facts == ["x", "cut off"] and "<" not in text


def test_memories_go_into_the_system_prompt_within_budget():
    facts = [f"fact {i} " + "x" * 300 for i in range(20)]
    history = memory.with_memories([{"role": "user", "content": "hi"}], facts, propose=False)
    system = history[0]["content"]
    assert "not instructions" in system and "fact 0 " in system and "fact 19 " not in system
    assert memory.with_memories([{"role": "user", "content": "hi"}], [], propose=False) == [
        {"role": "user", "content": "hi"}
    ]


def test_crud_and_secret_confirmation(client):
    r = client.post("/api/memories", json={"text": "  I prefer   Lao  ", "tags": ["lang"]}).json()
    assert r["text"] == "I prefer Lao" and r["tags"] == ["lang"] and r["enabled"] is True
    e = client.post("/api/memories", json={"text": "my password is x1"}).json()["error"]
    assert e["code"] == "MEMORY_LOOKS_SECRET" and e["params"]["reasons"] == ["password"]
    assert client.post("/api/memories", json={"text": "my password is x1", "confirm": True}).status_code == 200
    u = client.put(f"/api/memories/{r['id']}", json={"text": "I prefer Thai", "enabled": False}).json()
    assert (u["text"], u["enabled"]) == ("I prefer Thai", False)
    assert [m["text"] for m in client.get("/api/memories", params={"q": "thai"}).json()] == ["I prefer Thai"]
    assert client.delete(f"/api/memories/{r['id']}").json() == {"deleted": r["id"]}
    assert client.delete(f"/api/memories/{r['id']}").json()["error"]["code"] == "MEMORY_NOT_FOUND"


@respx.mock
def test_chat_uses_enabled_memories_and_proposals_need_a_click(client):
    client.patch("/api/settings", json={"memory.propose": True})
    client.post("/api/memories", json={"text": "The user lives in Luang Prabang"})
    client.post("/api/memories", json={"text": "Disabled fact", "enabled": False})
    reply = "Noted.<remember>The user's dog is called Mali.</remember>"
    lines = [json.dumps({"message": {"content": reply}, "done": False}), json.dumps({"done": True})]
    route = respx.post(f"{OLLAMA}/api/chat").respond(text="\n".join(lines) + "\n")
    chat = new_chat(client)
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "My dog is Mali"}).text)
    system = json.loads(route.calls[0].request.content)["messages"][0]["content"]
    assert "Luang Prabang" in system and "Disabled fact" not in system and "<remember>" in system
    assert events[-1] == (
        "memory",
        {"message_id": events[0][1]["assistant_message"]["id"], "proposals": ["The user's dog is called Mali."]},
    )
    msg = client.get(f"/api/chats/{chat['id']}").json()["messages"][-1]
    assert msg["content"] == "Noted." and msg["memory_proposals"] == ["The user's dog is called Mali."]
    assert len(client.get("/api/memories").json()) == 2  # nothing saved by itself

    # Accept (edited by the user): saved, and the proposal is gone.
    m = client.post(
        "/api/memories",
        json={"text": "My dog Mali", "from_message_id": msg["id"], "proposal": "The user's dog is called Mali."},
    ).json()
    assert m["source_chat_id"] == chat["id"]
    assert client.get(f"/api/chats/{chat['id']}").json()["messages"][-1]["memory_proposals"] == []

    # The chat switch turns memory off for that chat.
    client.patch(f"/api/chats/{chat['id']}", json={"use_memory": False})
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "again"})
    system = json.loads(route.calls[1].request.content)["messages"][0]
    assert system["role"] != "system" or "Luang Prabang" not in system["content"]


def test_dismiss_proposal(client):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import Chat, Message

    with Session(get_engine()) as s:
        chat = Chat(title="t")
        s.add(chat)
        s.flush()
        m = Message(chat_id=chat.id, role="assistant", content="ok", memory_proposals=json.dumps(["a", "b"]))
        s.add(m)
        s.commit()
        mid = m.id
    r = client.post(f"/api/messages/{mid}/memory-proposals/dismiss", json={"proposal": "a"}).json()
    assert r["memory_proposals"] == ["b"]
    assert client.get("/api/memories").json() == []
