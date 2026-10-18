"""Temporary chats (PHASE12.md item 94)."""

import json

import respx

from tests.test_knowledge import OLLAMA, ollama_reply


def _temp(client):
    chat = client.post("/api/chats", json={"temporary": True}).json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "a:1b"})
    return chat, url


@respx.mock
def test_a_temporary_chat_is_not_listed_searched_saved_or_remembered(client, cfg):
    client.patch("/api/settings", json={"chat.auto_title": True, "memory.propose": True})
    client.post("/api/memories", json={"text": "The user lives in Vientiane."})
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("A secret answer about zebras."))
    chat, url = _temp(client)
    assert chat["temporary"] is True
    client.post(f"{url}/messages", json={"content": "zebras secret?"})
    assert route.call_count == 1  # no title call
    system = json.loads(route.calls[0].request.content)["messages"][0]["content"] if route.calls else ""
    assert "Vientiane" not in system and "remember" not in system.lower()
    assert all(c["id"] != chat["id"] for c in client.get("/api/chats").json())
    assert client.get("/api/search", params={"q": "zebras"}).json() == []
    logs = cfg.data_dir / "chat_logs"
    assert not logs.exists() or not any(chat["id"] in p.name for p in logs.iterdir())
    assert client.get(url).status_code == 200  # still open while in use


def test_only_one_temporary_chat_lives_and_normal_chats_are_kept(client):
    first, _ = _temp(client)
    normal = client.post("/api/chats").json()
    second, _ = _temp(client)
    assert client.get(f"/api/chats/{first['id']}").status_code == 404
    assert client.get(f"/api/chats/{second['id']}").status_code == 200
    assert client.get(f"/api/chats/{normal['id']}").status_code == 200


def test_temporary_chats_are_gone_after_a_restart(cfg):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.conftest import PORT

    with TestClient(create_app(cfg, PORT), base_url=f"http://127.0.0.1:{PORT}") as c:
        chat = c.post("/api/chats", json={"temporary": True}).json()
    with TestClient(create_app(cfg, PORT), base_url=f"http://127.0.0.1:{PORT}") as c:
        assert c.get(f"/api/chats/{chat['id']}").status_code == 404


def test_a_temporary_chat_can_be_kept_but_a_normal_one_never_becomes_temporary(client):
    """Phase 14 (Look): "Keep in chats" turns the temporary Look chat into a normal one."""
    chat = client.post("/api/chats", json={"temporary": True}).json()
    assert all(c["id"] != chat["id"] for c in client.get("/api/chats").json())
    kept = client.patch(f"/api/chats/{chat['id']}", json={"keep": True, "title": "Look"}).json()
    assert kept["temporary"] is False and kept["title"] == "Look"
    assert any(c["id"] == chat["id"] for c in client.get("/api/chats").json())
    again = client.patch(f"/api/chats/{chat['id']}", json={"keep": False}).json()
    assert again["temporary"] is False
