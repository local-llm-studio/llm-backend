"""Regenerate, edit-and-resend and switching versions in the message tree."""

import json

import respx

OLLAMA = "http://localhost:11434"


def reply(text):
    lines = [json.dumps({"message": {"content": text}, "done": False}), json.dumps({"done": True})]
    respx.post(f"{OLLAMA}/api/chat").respond(text="\n".join(lines) + "\n")


def new_chat(client):
    chat = client.post("/api/chats").json()
    return client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "m"}).json()


def path(client, chat_id):
    return [(m["role"], m["content"]) for m in client.get(f"/api/chats/{chat_id}").json()["messages"]]


@respx.mock
def test_edit_creates_user_sibling_and_switching_restores_old_branch(client):
    chat = new_chat(client)
    reply("A1")
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "Q1"})
    reply("A2")
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "Q2"})
    msgs = client.get(f"/api/chats/{chat['id']}").json()["messages"]
    q2 = msgs[2]

    reply("A2 edited")
    route = respx.routes[0]
    client.post(f"/api/messages/{q2['id']}/edit", json={"content": "Q2 edited"})
    assert path(client, chat["id"]) == [
        ("user", "Q1"),
        ("assistant", "A1"),
        ("user", "Q2 edited"),
        ("assistant", "A2 edited"),
    ]
    # The model saw the edited question after the shared history, not the old one.
    sent = json.loads(route.calls[-1].request.content)["messages"]
    assert [m["content"] for m in sent] == ["Q1", "A1", "Q2 edited"]

    edited = client.get(f"/api/chats/{chat['id']}").json()["messages"][2]
    assert edited["version"] == {"index": 2, "count": 2, "ids": [q2["id"], edited["id"]]}

    # Switch back to version 1 of the question: its own answer comes back with it.
    client.post(f"/api/messages/{q2['id']}/activate")
    assert path(client, chat["id"]) == [("user", "Q1"), ("assistant", "A1"), ("user", "Q2"), ("assistant", "A2")]


@respx.mock
def test_activate_follows_newest_reply(client):
    chat = new_chat(client)
    reply("first")
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "Q"})
    first = client.get(f"/api/chats/{chat['id']}").json()["messages"][1]
    reply("second")
    client.post(f"/api/messages/{first['id']}/regenerate")
    user = client.get(f"/api/chats/{chat['id']}").json()["messages"][0]
    client.post(f"/api/messages/{first['id']}/activate")
    assert path(client, chat["id"])[-1] == ("assistant", "first")
    client.post(f"/api/messages/{user['id']}/activate")
    assert path(client, chat["id"])[-1] == ("assistant", "second")


def test_edit_rejects_assistant_messages(client):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import Message

    chat = new_chat(client)
    with Session(get_engine()) as s:
        m = Message(chat_id=chat["id"], role="assistant", content="x")
        s.add(m)
        s.commit()
        mid = m.id
    r = client.post(f"/api/messages/{mid}/edit", json={"content": "y"})
    assert r.json()["error"]["code"] == "CANNOT_EDIT"
