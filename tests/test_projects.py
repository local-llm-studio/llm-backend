"""Projects: a chat folder's instructions and chosen documents (PHASE11.md item 86)."""

import json

import respx

from tests.test_knowledge import OLLAMA, embed_route, ollama_reply, setup_model, sse_events, upload, wait_ready


def _chat_in(client, folder_id):
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(
        url, json={"provider": "ollama", "model": "a:1b", "system_prompt": "Be brief.", "folder_id": folder_id}
    )
    return url


def test_folder_project_fields_are_kept_and_checked(client):
    folder = client.post("/api/folders", json={"name": "Farm"}).json()
    assert folder["instructions"] == "" and folder["document_ids"] is None
    url = f"/api/folders/{folder['id']}"
    r = client.patch(url, json={"instructions": "  Answer as a farm adviser.  ", "document_ids": ["nope"]}).json()
    assert r["instructions"] == "Answer as a farm adviser." and r["document_ids"] == []  # unknown ids dropped
    assert client.patch(url, json={"all_documents": True}).json()["document_ids"] is None
    assert client.patch(url, json={"name": "Farm 2"}).json()["name"] == "Farm 2"  # renaming still works
    assert client.patch(url, json={"instructions": "x" * 4001}).status_code == 422


@respx.mock
def test_project_instructions_go_into_the_system_prompt(client):
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    folder = client.post("/api/folders", json={"name": "Farm"}).json()
    client.patch(f"/api/folders/{folder['id']}", json={"instructions": "Answer as a farm adviser."})
    url = _chat_in(client, folder["id"])
    client.post(f"{url}/messages", json={"content": "hi"})
    system = json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    assert system.startswith("Be brief.") and 'Instructions of the project "Farm":\nAnswer as a farm adviser.' in system
    # out of the folder: no project instructions
    client.patch(url, json={"folder_id": None})
    client.post(f"{url}/messages", json={"content": "hi"})
    assert "project" not in json.loads(route.calls[-1].request.content)["messages"][0]["content"]


@respx.mock
def test_a_project_searches_only_its_documents(client):
    setup_model(client)
    embed_route()
    upload(client, "farm.txt", b"The rice harvest is in October.")
    upload(client, "songs.txt", b"The rice song is sung in October too.")
    wait_ready(client)
    docs = {d["name"]: d["id"] for d in client.get("/api/knowledge/documents").json()}
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("October [1]."))
    folder = client.post("/api/folders", json={"name": "Farm"}).json()
    client.patch(f"/api/folders/{folder['id']}", json={"document_ids": [docs["songs.txt"]]})
    url = _chat_in(client, folder["id"])
    client.patch(url, json={"use_knowledge": True})
    events = sse_events(client.post(f"{url}/messages", json={"content": "rice October?"}).text)
    names = {i["name"] for i in next(d for e, d in events if e == "start")["assistant_message"]["sources"]["items"]}
    assert names == {"songs.txt"}
    system = json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    assert "farm.txt" not in system


@respx.mock
def test_small_project_documents_go_in_full(client):
    setup_model(client)
    embed_route()
    upload(client, "farm.txt", b"The rice harvest is in October.\n\nPlant again in May.")
    wait_ready(client)
    doc = client.get("/api/knowledge/documents").json()[0]["id"]
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("May [1]."))
    folder = client.post("/api/folders", json={"name": "Farm"}).json()
    client.patch(f"/api/folders/{folder['id']}", json={"document_ids": [doc]})
    url = _chat_in(client, folder["id"])
    client.patch(url, json={"use_knowledge": True})
    events = sse_events(client.post(f"{url}/messages", json={"content": "when to plant?"}).text)
    sources = next(d for e, d in events if e == "start")["assistant_message"]["sources"]
    assert sources["whole"] is True and [(i["name"], i["part"]) for i in sources["items"]] == [("farm.txt", 0)]
    system = json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    assert "project documents in full" in system and "Plant again in May." in system


@respx.mock
def test_large_project_documents_are_searched(client):
    setup_model(client)
    embed_route()
    upload(client, "big.txt", ("rice " * 400).encode())  # 2000 characters
    wait_ready(client)
    doc = client.get("/api/knowledge/documents").json()[0]["id"]
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    folder = client.post("/api/folders", json={"name": "Farm"}).json()
    client.patch(f"/api/folders/{folder['id']}", json={"document_ids": [doc]})
    url = _chat_in(client, folder["id"])
    client.patch(url, json={"use_knowledge": True, "params": {"num_ctx": 1024}})  # room for ~800 characters
    events = sse_events(client.post(f"{url}/messages", json={"content": "rice?"}).text)
    sources = next(d for e, d in events if e == "start")["assistant_message"]["sources"]
    assert not sources.get("whole") and all(i["part"] >= 1 for i in sources["items"])
    system = json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    assert "excerpts from the user's own documents" in system


def test_budget_follows_the_context():
    from app.rag import whole

    assert whole.budget(None) == int(4096 * 0.4 * 2)
    assert whole.budget(8192) == int(8192 * 0.4 * 2)
    assert whole.budget(1_000_000) == whole.MAX_CHARS
