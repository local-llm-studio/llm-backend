"""Projects as their own place: an emoji, what new chats start with, the summary, own memories."""

import json
import os
import time

import respx

from tests.test_knowledge import OLLAMA, ollama_reply
from tests.test_projects import _chat_in


def _project(client, name="Farm"):
    return client.post("/api/folders", json={"name": name}).json()


def test_emoji_and_new_chat_defaults_are_kept_and_checked(client):
    f = _project(client)
    assert f["icon"] == "" and f["defaults"] == {} and f["summary"] is None
    url = f"/api/folders/{f['id']}"
    r = client.patch(url, json={"icon": " 🌾 ", "defaults": {"provider": "ollama", "model": "a:1b"}}).json()
    assert r["icon"] == "🌾" and r["defaults"] == {"provider": "ollama", "model": "a:1b"}
    assert client.patch(url, json={"defaults": {"provider": "nope", "model": "x"}}).json()["error"]["code"] == (
        "UNKNOWN_PROVIDER"
    )
    assert client.patch(url, json={"defaults": {"ai_id": "nope"}}).json()["error"]["code"] == "AI_NOT_FOUND"
    assert client.patch(url, json={"defaults": {}}).json()["defaults"] == {}  # all empty: nothing
    assert client.patch(url, json={"name": "Farm 2"}).json()["icon"] == "🌾"  # other changes keep it


@respx.mock
def test_summary_reads_its_chats_and_uses_the_newest_chats_model(client):
    f = _project(client)
    url = _chat_in(client, f["id"])
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion"]})
    respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("Plant rice in June."))
    client.post(f"{url}/messages", json={"content": "When do I plant rice?"})
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("## ເຮັດແລ້ວ\n- asked about rice"))
    r = client.post(f"/api/folders/{f['id']}/summary", json={"lang": "lo"}).json()
    assert r["summary"] == "## ເຮັດແລ້ວ\n- asked about rice" and r["summary_at"]
    sent = json.loads(route.calls[-1].request.content)
    assert sent["model"] == "a:1b"  # the chat's model (the project has no default)
    assert "Lao" in sent["messages"][0]["content"] and "ຍັງຕ້ອງເຮັດ" in sent["messages"][0]["content"]
    assert (
        "When do I plant rice?" in sent["messages"][1]["content"]
        and "Plant rice in June." in sent["messages"][1]["content"]
    )
    assert client.get("/api/folders").json()[0]["summary"].startswith("## ເຮັດແລ້ວ")  # kept


def test_summary_needs_chats_and_a_model(client):
    f = _project(client)
    r = client.post(f"/api/folders/{f['id']}/summary", json={"lang": "en"}).json()
    assert r["error"]["code"] == "PROJECT_NO_CHATS"
    chat = client.post("/api/chats").json()  # no model chosen yet
    client.patch(f"/api/chats/{chat['id']}", json={"folder_id": f["id"]})
    r = client.post(f"/api/folders/{f['id']}/summary", json={"lang": "en"}).json()
    assert r["error"]["code"] == "PROJECT_NO_MODEL"


@respx.mock
def test_a_projects_memories_are_used_only_in_its_chats_and_go_with_it(client):
    farm, shop = _project(client, "Farm"), _project(client, "Shop")
    client.post("/api/memories", json={"text": "Everyone: the user lives in Vientiane"})
    m = client.post(
        "/api/memories", json={"text": "Farm: 3 hectares of rice", "project_id": farm["id"], "set_project": True}
    ).json()
    assert m["project_id"] == farm["id"]
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))

    def system_of(url):
        client.post(f"{url}/messages", json={"content": "hi"})
        return json.loads(route.calls[-1].request.content)["messages"][0]["content"]

    farm_chat, shop_chat = _chat_in(client, farm["id"]), _chat_in(client, shop["id"])
    assert "3 hectares" in system_of(farm_chat) and "Vientiane" in system_of(farm_chat)
    assert "3 hectares" not in system_of(shop_chat) and "Vientiane" in system_of(shop_chat)

    # moved to every chat, and back; an unknown project is refused
    body = {"text": m["text"], "set_project": True}
    assert client.put(f"/api/memories/{m['id']}", json={**body, "project_id": None}).json()["project_id"] is None
    client.put(f"/api/memories/{m['id']}", json={**body, "project_id": farm["id"]})
    assert client.put(f"/api/memories/{m['id']}", json={**body, "project_id": "nope"}).status_code == 404
    # an edit without set_project keeps it where it is
    assert client.put(f"/api/memories/{m['id']}", json={"text": "Farm: 4 hectares"}).json()["project_id"] == farm["id"]

    client.delete(f"/api/folders/{farm['id']}")
    left = [x["text"] for x in client.get("/api/memories").json()]
    assert left == ["Everyone: the user lives in Vientiane"]


@respx.mock
def test_a_proposal_accepted_in_a_project_chat_belongs_to_the_project(client):
    client.patch("/api/settings", json={"memory.propose": True})
    farm = _project(client)
    url = _chat_in(client, farm["id"])
    respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("Noted.<remember>The farm grows rice.</remember>"))
    client.post(f"{url}/messages", json={"content": "We grow rice"})
    msg = client.get(url).json()["messages"][-1]
    m = client.post(
        "/api/memories",
        json={"text": "The farm grows rice.", "from_message_id": msg["id"], "proposal": "The farm grows rice."},
    ).json()
    assert m["project_id"] == farm["id"]


@respx.mock
def test_linked_projects_go_both_ways_and_share_memories_and_summaries(client):
    farm, shop, other = _project(client, "Farm"), _project(client, "Shop"), _project(client, "Other")
    r = client.patch(f"/api/folders/{farm['id']}", json={"links": [shop["id"], "nope", farm["id"]]}).json()
    assert r["links"] == [shop["id"]]  # unknown ids and itself are dropped
    by_id = {f["id"]: f for f in client.get("/api/folders").json()}
    assert by_id[shop["id"]]["links"] == [farm["id"]]  # both ways
    assert by_id[other["id"]]["links"] == []

    client.post("/api/memories", json={"text": "Shop: open 8 to 5", "project_id": shop["id"], "set_project": True})
    client.post("/api/memories", json={"text": "Other: secret plan", "project_id": other["id"], "set_project": True})
    client.patch(f"/api/folders/{shop['id']}", json={"instructions": "Sell rice."})
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    url = _chat_in(client, farm["id"])
    client.post(f"{url}/messages", json={"content": "hi"})
    system = json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    assert "Shop: open 8 to 5" in system and "Other: secret plan" not in system
    assert 'Linked project "Shop"' in system and "Sell rice." in system

    # unlinking (from either side) removes it from both; deleting a project leaves no link behind
    client.patch(f"/api/folders/{shop['id']}", json={"links": []})
    assert {f["id"]: f for f in client.get("/api/folders").json()}[farm["id"]]["links"] == []
    client.patch(f"/api/folders/{farm['id']}", json={"links": [other["id"]]})
    client.delete(f"/api/folders/{other['id']}")
    assert {f["id"]: f for f in client.get("/api/folders").json()}[farm["id"]]["links"] == []


def test_a_linked_projects_documents_are_searched_too(client):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import ChatFolder, Document
    from app.routers import folders as folders_router

    farm, shop = _project(client, "Farm"), _project(client, "Shop")
    with Session(get_engine()) as s:
        s.add(Document(id="d-page", name="page.pdf", path="x"))
        s.add(Document(id="d-shop", name="shop.pdf", path="x", project_id=shop["id"]))
        s.add(Document(id="d-farm", name="farm.pdf", path="x", project_id=farm["id"]))
        s.commit()
    client.patch(f"/api/folders/{farm['id']}", json={"document_ids": ["d-farm"]})
    with Session(get_engine()) as s:
        f = s.get(ChatFolder, farm["id"])
        assert folders_router.project_documents(s, f) == ["d-farm"]  # not linked yet
    client.patch(f"/api/folders/{farm['id']}", json={"links": [shop["id"]]})
    with Session(get_engine()) as s:
        assert folders_router.project_documents(s, s.get(ChatFolder, farm["id"])) == ["d-farm", "d-shop"]
        # all documents (no choice): the Documents page's, plus the linked project's own
        assert folders_router.project_documents(s, s.get(ChatFolder, shop["id"])) == ["d-page", "d-farm"]


def test_project_notes_can_be_written_changed_and_go_with_the_project(client):
    farm = _project(client)
    assert client.get(f"/api/folders/{farm['id']}/notes").json() == []
    n = client.post(
        f"/api/folders/{farm['id']}/notes", json={"title": " Harvest ", "body": "- [ ] rent a truck"}
    ).json()
    assert n["title"] == "Harvest" and n["body"] == "- [ ] rent a truck"
    u = client.put(f"/api/notes/{n['id']}", json={"title": "Harvest", "body": "- [x] rent a truck"}).json()
    assert u["body"] == "- [x] rent a truck" and u["updated_at"] >= n["updated_at"]
    assert [x["id"] for x in client.get(f"/api/folders/{farm['id']}/notes").json()] == [n["id"]]
    assert client.put("/api/notes/nope", json={"title": "x"}).json()["error"]["code"] == "NOTE_NOT_FOUND"
    assert client.post("/api/folders/nope/notes", json={}).json()["error"]["code"] == "FOLDER_NOT_FOUND"
    second = client.post(f"/api/folders/{farm['id']}/notes", json={"title": "Prices"}).json()
    assert client.delete(f"/api/notes/{second['id']}").json() == {"deleted": second["id"]}
    client.delete(f"/api/folders/{farm['id']}")
    from sqlmodel import Session, select

    from app.db import get_engine
    from app.models import ProjectNote

    with Session(get_engine()) as s:
        assert s.exec(select(ProjectNote)).all() == []


@respx.mock
def test_roles_keep_each_project_to_its_part_and_point_to_the_linked_one(client):
    api, ui = _project(client, "llm"), _project(client, "mml")
    r = client.patch(
        f"/api/folders/{api['id']}", json={"role": "  the backend   and its API ", "links": [ui["id"]]}
    ).json()
    assert r["role"] == "the backend and its API"
    # a role given to the other project from this one (its own setting)
    assert client.patch(f"/api/folders/{ui['id']}", json={"role": "the screens"}).json()["role"] == "the screens"
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))

    def system_of(folder_id):
        url = _chat_in(client, folder_id)
        client.post(f"{url}/messages", json={"content": "hi"})
        return json.loads(route.calls[-1].request.content)["messages"][0]["content"]

    s = system_of(api["id"])
    assert "This project's part of the work: the backend and its API. Keep to this part." in s
    assert 'Linked project "mml"' in s and "Its part of the work: the screens." in s
    s = system_of(ui["id"])
    assert "part of the work: the screens. Keep" in s and "Its part of the work: the backend and its API." in s
    assert client.patch(f"/api/folders/{api['id']}", json={"role": "x" * 501}).status_code == 422


@respx.mock
def test_a_project_chat_reads_its_notes_unless_switched_off(client):
    farm, shop = _project(client, "Farm"), _project(client, "Shop")
    client.post(
        f"/api/folders/{farm['id']}/notes", json={"icon": "🌾", "title": "Harvest", "body": "- [ ] rent a truck"}
    )
    client.post(f"/api/folders/{shop['id']}/notes", json={"title": "Prices", "body": "rice 9000 kip"})
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    url = _chat_in(client, farm["id"])
    assert client.get(url).json()["use_notes"] is True
    client.post(f"{url}/messages", json={"content": "hi"})
    system = json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    assert "Notes the user wrote in this project" in system and "## Harvest\n- [ ] rent a truck" in system
    assert "9000 kip" not in system  # another project's notes stay out
    client.patch(url, json={"use_notes": False})
    client.post(f"{url}/messages", json={"content": "again"})
    first = json.loads(route.calls[-1].request.content)["messages"][0]
    assert "rent a truck" not in first["content"]
    assert client.get(f"/api/folders/{farm['id']}/notes").json()[0]["icon"] == "🌾"


def test_a_note_keeps_its_blocks_beside_its_markdown(client):
    farm = _project(client)
    doc = json.dumps([{"type": "codeBlock", "props": {"language": "python"}, "content": "print(1)"}])
    md = "```python\nprint(1)\n```"
    n = client.post(f"/api/folders/{farm['id']}/notes", json={"title": "Code", "body": md, "doc": doc}).json()
    assert n["doc"] == doc and n["body"].startswith("```python")
    # an edit without blocks (an older app) keeps them
    assert client.put(f"/api/notes/{n['id']}", json={"title": "Code 2", "body": "x"}).json()["doc"] == doc


def test_a_project_links_to_at_most_five_on_either_side(client):
    hub = _project(client, "Hub")
    others = [_project(client, f"P{i}")["id"] for i in range(6)]
    url = f"/api/folders/{hub['id']}"
    r = client.patch(url, json={"links": others})  # six
    assert r.status_code == 409 and r.json()["error"] == {
        "code": "PROJECT_LINKS_FULL",
        "params": {"project": "Hub", "max": 5},
    }
    assert client.patch(url, json={"links": others[:5]}).json()["links"] == others[:5]
    # Hub is full: another project linking to it is refused on Hub's side
    late = _project(client, "Late")
    r = client.patch(f"/api/folders/{late['id']}", json={"links": [hub["id"]]})
    assert r.status_code == 409 and r.json()["error"]["params"]["project"] == "Hub"


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def test_a_note_picture_stays_on_this_pc_and_only_pictures_are_taken(client):
    farm = _project(client)
    r = client.post(f"/api/folders/{farm['id']}/note-files", content=PNG).json()
    assert r["url"].startswith(f"/api/note-files/{farm['id']}/") and r["url"].endswith(".png")
    got = client.get(r["url"])
    assert got.status_code == 200 and got.headers["content-type"] == "image/png"
    assert got.headers["x-content-type-options"] == "nosniff"
    assert (
        client.post(f"/api/folders/{farm['id']}/note-files", content=b"<svg onload=alert(1)>").json()["error"]["code"]
        == "FILE_TYPE_NOT_SUPPORTED"
    )
    assert client.get(f"/api/note-files/{farm['id']}/..%2F..%2Fapp.db").status_code == 404
    assert client.get(f"/api/note-files/{farm['id']}/notes.txt").status_code == 404
    client.delete(f"/api/folders/{farm['id']}")
    assert client.get(r["url"]).status_code == 404  # gone with the project


def test_a_picture_no_note_shows_goes_a_day_later(client):
    farm = _project(client)
    kept = client.post(f"/api/folders/{farm['id']}/note-files", content=PNG).json()["url"]
    dropped = client.post(f"/api/folders/{farm['id']}/note-files", content=PNG).json()["url"]
    fresh = client.post(f"/api/folders/{farm['id']}/note-files", content=PNG).json()["url"]
    note = client.post(f"/api/folders/{farm['id']}/notes", json={"title": "Field", "body": f"![a]({kept})"}).json()
    folder = client.app.state.cfg.data_dir / "notes" / farm["id"]
    day_ago = time.time() - 25 * 3600
    for url in (kept, dropped):
        os.utime(folder / url.rsplit("/", 1)[1], (day_ago, day_ago))
    client.put(f"/api/notes/{note['id']}", json={"title": "Field", "body": f"still ![a]({kept})"})
    assert client.get(kept).status_code == 200  # shown in the note
    assert client.get(dropped).status_code == 404  # in no note, for over a day
    assert client.get(fresh).status_code == 200  # in no note yet, but just added (Undo can bring it back)
    # a picture shown for long and then removed still has its day: the day counts from its removal
    client.delete(f"/api/notes/{note['id']}")
    assert client.get(kept).status_code == 200


@respx.mock
def test_ai_helps_in_a_note_with_the_projects_model(client):
    farm = _project(client)
    client.patch(f"/api/folders/{farm['id']}", json={"defaults": {"provider": "ollama", "model": "a:1b"}})
    note = client.post(f"/api/folders/{farm['id']}/notes", json={"title": "Plan", "body": "rice in June"}).json()
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion"]})
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ເຂົ້າໃນເດືອນມິຖຸນາ"))
    r = client.post(f"/api/notes/{note['id']}/ai", json={"action": "translate", "text": "rice in June", "target": "lo"})
    assert r.json() == {"text": "ເຂົ້າໃນເດືອນມິຖຸນາ"}
    sent = json.loads(route.calls[-1].request.content)
    assert sent["model"] == "a:1b" and "into Lao" in sent["messages"][0]["content"]
    assert sent["messages"][1]["content"] == "rice in June"
    assert (
        client.post(f"/api/notes/{note['id']}/ai", json={"action": "summarize", "text": " "}).json()["error"]["code"]
        == "NOTE_AI_EMPTY"
    )
    assert client.post(f"/api/notes/{note['id']}/ai", json={"action": "hack", "text": "x"}).status_code == 422


def test_search_finds_notes_and_says_which_project_a_chat_is_in(client):
    farm = _project(client)
    client.post(f"/api/folders/{farm['id']}/notes", json={"title": "Harvest", "body": "rent a truck in October"})
    client.post(f"/api/folders/{farm['id']}/notes", json={"title": "Other", "body": "nothing here"})
    found = client.get("/api/search/notes", params={"q": "truck"}).json()
    assert [n["title"] for n in found] == ["Harvest"] and found[0]["project_id"] == farm["id"]
    assert "\x02truck\x03" in found[0]["snippet"]
    assert client.get("/api/search/notes", params={"q": "100%"}).json() == []  # % is a letter, not a wildcard
    url = _chat_in(client, farm["id"])
    client.patch(url, json={"title": "Truck rental"})
    hits = client.get("/api/search", params={"q": "Truck"}).json()
    assert hits and hits[0]["project_id"] == farm["id"]
