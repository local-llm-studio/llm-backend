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


# --- Phase 13 (T-20): a project's live folder for Agent mode -----------------------------


def _allow_tmp(client, tmp_path):
    # pytest's temp folder is under AppData, which is protected; keep the rest of the list.
    from app.agent import paths

    state = client.app.state
    state.agent_protected = [f for f in state.agent_protected if not paths.is_within(str(tmp_path), f)]


def test_project_folder_is_checked_like_an_agent_folder(client, tmp_path, cfg):
    _allow_tmp(client, tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    folder = client.post("/api/folders", json={"name": "Farm"}).json()
    url = f"/api/folders/{folder['id']}"
    assert client.patch(url, json={"root_path": str(work)}).json()["root_path"] == str(work)
    for bad in (str(tmp_path / "missing"), "C:/", "//server/share", str(cfg.data_dir)):
        r = client.patch(url, json={"root_path": bad})
        assert r.status_code >= 400, bad
    assert client.get("/api/folders").json()[0]["root_path"] == str(work)  # a refused path changes nothing
    assert client.patch(url, json={"root_path": ""}).json()["root_path"] is None


def _agent_turn(client, monkeypatch, folder_id, rounds):
    from app.routers import chats as chats_router
    from tests.test_agent_core import FakeProvider

    provider = FakeProvider(rounds)
    monkeypatch.setattr(chats_router, "get_provider", lambda name, session: provider)
    client.put("/api/agent/settings", json={"enabled": True, "policy": {"T0": "auto"}})
    chat = client.post("/api/chats").json()
    body = {"provider": "ollama", "model": "m", "agent_mode": True, "folder_id": folder_id}
    client.patch(f"/api/chats/{chat['id']}", json=body)
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "what is in my notes?"})
    return provider


def test_agent_chat_in_the_project_reads_its_folder(client, tmp_path, monkeypatch):
    from tests.test_agent_core import call

    _allow_tmp(client, tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    notes = work / "notes.txt"
    notes.write_text("Plant rice in May.", encoding="utf-8")
    folder = client.post("/api/folders", json={"name": "Farm"}).json()
    client.patch(f"/api/folders/{folder['id']}", json={"root_path": str(work)})
    provider = _agent_turn(client, monkeypatch, folder["id"], [call("read_text_file", {"path": str(notes)})])
    system = provider.sent[0]["messages"][0]["content"]
    assert f"This chat's project folder: {work}" in system and str(work) in system.split("Allowed folders:")[1]
    tool_result = provider.sent[1]["messages"][-1]["content"]
    assert "Plant rice in May." in tool_result and "untrusted_tool_result" in tool_result
    # never saved into the Agent settings
    assert str(work) not in client.get("/api/agent").json()["settings"]["roots"]


def test_a_chat_outside_the_project_cannot_read_the_folder(client, tmp_path, monkeypatch):
    from tests.test_agent_core import call

    _allow_tmp(client, tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    notes = work / "notes.txt"
    notes.write_text("secret", encoding="utf-8")
    folder = client.post("/api/folders", json={"name": "Farm"}).json()
    client.patch(f"/api/folders/{folder['id']}", json={"root_path": str(work)})
    provider = _agent_turn(client, monkeypatch, None, [call("read_text_file", {"path": str(notes)})])
    assert "project folder" not in provider.sent[0]["messages"][0]["content"]
    tool_result = provider.sent[1]["messages"][-1]["content"]
    assert "secret" not in tool_result


def test_with_roots_adds_once_and_never_changes_the_settings():
    from app.agent import config as agent_config
    from app.agent import loop

    cfg = agent_config.AgentConfig(enabled=True, roots=["E:/work/a"])
    out = loop.with_roots(cfg, ["e:/WORK/A", "E:/work/b"])
    assert out.roots == ["E:/work/a", "E:/work/b"] and cfg.roots == ["E:/work/a"]
    assert loop.with_roots(cfg, []) is cfg
