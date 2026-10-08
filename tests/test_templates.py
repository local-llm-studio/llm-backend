"""Prompt library (Phase 7 item 30)."""


def body(**kw):
    return {"name": "Translator", "system_prompt": "Translate Lao to Thai.", "tags": ["lao", " thai ", "lao"], **kw}


def test_crud_and_validation(client):
    r = client.get("/api/templates").json()
    assert r == {"items": [], "seeded": False}
    t = client.post(
        "/api/templates", json=body(provider="ollama", model="qwen3:8b", params={"temperature": 0.2})
    ).json()
    assert t["tags"] == ["lao", "thai"] and t["params"] == {"temperature": 0.2} and t["provider"] == "ollama"
    t2 = client.put(f"/api/templates/{t['id']}", json=body(name="  Lao→Thai ", provider=None)).json()
    assert t2["name"] == "Lao→Thai" and t2["provider"] is None and t2["model"] is None
    for bad, code in [
        (body(provider="openai"), "UNKNOWN_PROVIDER"),
        (body(params={"temperature": 9}), "INVALID_PARAM"),
    ]:
        assert client.post("/api/templates", json=bad).json()["error"]["code"] == code
    assert client.post("/api/templates", json=body(name="")).status_code == 422
    assert client.delete(f"/api/templates/{t['id']}").json() == {"deleted": t["id"]}
    assert client.delete(f"/api/templates/{t['id']}").json()["error"]["code"] == "TEMPLATE_NOT_FOUND"


def test_starters_are_added_once(client):
    starters = {"items": [body(name="A"), body(name="B")]}
    assert client.post("/api/templates/seed", json=starters).json() == {"added": 2}
    assert client.post("/api/templates/seed", json=starters).json() == {"added": 0}
    r = client.get("/api/templates").json()
    assert r["seeded"] is True and [t["name"] for t in r["items"]] == ["A", "B"]
    # Deleting a starter does not bring it back.
    client.delete(f"/api/templates/{r['items'][0]['id']}")
    client.post("/api/templates/seed", json=starters)
    assert [t["name"] for t in client.get("/api/templates").json()["items"]] == ["B"]


def test_export_import_skips_duplicates(client):
    client.post("/api/templates", json=body())
    exported = client.get("/api/templates/export").json()
    import json

    data = json.loads(exported["content"])
    assert data["format"] == "local-llm-studio-templates" and data["templates"][0]["name"] == "Translator"
    data["templates"].append(body(name="Reviewer", system_prompt="Review code."))
    assert client.post("/api/templates/import", json=data).json() == {"imported": 1, "skipped": 1}
    assert (
        client.post("/api/templates/import", json={"format": "x", "templates": []}).json()["error"]["code"]
        == "IMPORT_INVALID"
    )
    bad = {"format": "local-llm-studio-templates", "templates": [{"name": ""}]}
    assert client.post("/api/templates/import", json=bad).json()["error"]["code"] == "IMPORT_INVALID"


def test_new_chat_from_template(client):
    t = client.post(
        "/api/templates", json=body(provider="lmstudio", model="google/gemma-4-e2b", params={"temperature": 0.3})
    ).json()
    chat = client.post("/api/chats", json={"template_id": t["id"]}).json()
    assert (chat["system_prompt"], chat["provider"], chat["model"], chat["params"]) == (
        "Translate Lao to Thai.",
        "lmstudio",
        "google/gemma-4-e2b",
        {"temperature": 0.3},
    )
    plain = client.post("/api/chats").json()  # without a body, as before
    assert plain["id"] != chat["id"]
    assert client.post("/api/chats", json={"template_id": "nope"}).json()["error"]["code"] == "TEMPLATE_NOT_FOUND"


def test_my_ai_flags_apply_to_new_chats(client, monkeypatch):
    from app.agent import admin

    monkeypatch.setattr(admin, "is_elevated", lambda: False)
    t = client.post(
        "/api/templates",
        json=body(purpose="documents", use_knowledge=True, use_memory=False, agent_mode=True, pivot_lang="en"),
    ).json()
    assert (t["purpose"], t["use_knowledge"], t["use_memory"], t["agent_mode"], t["pivot_lang"]) == (
        "documents",
        True,
        False,
        True,
        "en",
    )
    chat = client.post("/api/chats", json={"template_id": t["id"]}).json()
    # Agent mode is not allowed yet (master switch off), so the chat starts without it.
    assert (chat["use_knowledge"], chat["use_memory"], chat["pivot_lang"], chat["agent_mode"]) == (
        True,
        False,
        "en",
        False,
    )
    client.put("/api/agent/settings", json={"enabled": True})
    assert client.post("/api/chats", json={"template_id": t["id"]}).json()["agent_mode"] is True
    assert client.post("/api/templates", json=body(purpose="evil")).status_code == 422
