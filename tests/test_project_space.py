"""Projects as their own place: an emoji, what new chats start with, the summary, own memories."""

import json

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
