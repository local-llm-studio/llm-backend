"""Prompt library (PHASE12.md item 95)."""


def test_prompts_are_saved_listed_by_title_changed_and_deleted(client):
    a = client.post("/api/prompts", json={"title": "  translate ", "text": "Translate to Lao:\n"}).json()
    client.post("/api/prompts", json={"title": "Email", "text": "Write a polite email about"})
    assert [p["title"] for p in client.get("/api/prompts").json()] == ["Email", "translate"]
    assert a["text"] == "Translate to Lao:"  # trimmed
    r = client.put(f"/api/prompts/{a['id']}", json={"title": "Translate", "text": "Translate to Thai:"}).json()
    assert r["title"] == "Translate" and r["text"] == "Translate to Thai:"
    assert client.delete(f"/api/prompts/{a['id']}").json() == {"deleted": a["id"]}
    assert client.put(f"/api/prompts/{a['id']}", json={"title": "x", "text": "y"}).status_code == 404


def test_prompt_fields_are_checked(client):
    assert client.post("/api/prompts", json={"title": "   ", "text": "x"}).status_code == 422
    assert client.post("/api/prompts", json={"title": "x", "text": "y" * 8001}).status_code == 422
