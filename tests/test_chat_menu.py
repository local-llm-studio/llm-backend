"""Chat list actions: rename, pin, tags, delete; token counts for the context meter."""

import json

import respx

OLLAMA = "http://localhost:11434"


def mock_reply(text="ok", prompt_tokens=12, completion_tokens=3):
    lines = [
        json.dumps({"message": {"content": text}, "done": False}),
        json.dumps({"done": True, "prompt_eval_count": prompt_tokens, "eval_count": completion_tokens}),
    ]
    respx.post(f"{OLLAMA}/api/chat").respond(text="\n".join(lines) + "\n")


def new_chat(client):
    chat = client.post("/api/chats").json()
    return client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "m"}).json()


def test_rename_and_pin_order(client):
    a, b = new_chat(client), new_chat(client)
    client.patch(f"/api/chats/{a['id']}", json={"title": "Renamed", "pinned": True})
    chats = client.get("/api/chats").json()
    assert chats[0]["id"] == a["id"] and chats[0]["pinned"] and chats[0]["title"] == "Renamed"
    assert {c["id"] for c in chats} == {a["id"], b["id"]}


def test_tags_are_normalised_and_unused_tags_removed(client):
    chat = new_chat(client)
    r = client.put(f"/api/chats/{chat['id']}/tags", json={"names": ["Work", " work ", "ລາວ", ""]})
    assert r.json()["tags"] == ["work", "ລາວ"]
    assert client.get("/api/tags").json() == ["work", "ລາວ"]
    assert client.get("/api/chats").json()[0]["tags"] == ["work", "ລາວ"]
    client.put(f"/api/chats/{chat['id']}/tags", json={"names": ["ไทย"]})
    assert client.get("/api/tags").json() == ["ไทย"]


def test_tag_too_long_rejected(client):
    chat = new_chat(client)
    r = client.put(f"/api/chats/{chat['id']}/tags", json={"names": ["x" * 41]})
    assert r.json()["error"]["code"] == "INVALID_TAG"


@respx.mock
def test_delete_removes_messages_and_search_rows(client):
    from sqlalchemy import text

    from app.db import get_engine

    mock_reply()
    chat = new_chat(client)
    client.put(f"/api/chats/{chat['id']}/tags", json={"names": ["temp"]})
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "hello there"})
    assert client.delete(f"/api/chats/{chat['id']}").json() == {"deleted": chat["id"]}
    assert client.get(f"/api/chats/{chat['id']}").json()["error"]["code"] == "CHAT_NOT_FOUND"
    with get_engine().connect() as conn:
        for table in ("messages", "messages_fts", "chats_fts", "chat_tags", "tags"):
            assert conn.execute(text(f"SELECT count(*) FROM {table}")).scalar() == 0, table


@respx.mock
def test_token_counts_saved_for_context_meter(client):
    mock_reply(prompt_tokens=120, completion_tokens=30)
    chat = new_chat(client)
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "hi"})
    reply = client.get(f"/api/chats/{chat['id']}").json()["messages"][-1]
    assert (reply["prompt_tokens"], reply["completion_tokens"]) == (120, 30)


@respx.mock
def test_lmstudio_reports_context_length(client):
    respx.get("http://localhost:1234/api/v1/models").respond(
        json={
            "models": [
                {
                    "type": "llm",
                    "key": "a",
                    "loaded_instances": [{"config": {"context_length": 8192}}],
                    "max_context_length": 131072,
                },
                {"type": "llm", "key": "b", "loaded_instances": [], "max_context_length": 32768},
            ]
        }
    )
    models = client.get("/api/providers/lmstudio/models").json()
    assert [(m["name"], m["context_length"]) for m in models] == [("a", 8192), ("b", 32768)]
