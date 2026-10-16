"""Answer style (Settings > General): layout rules the model follows by itself."""

import json

import respx

from app.services import answer_style
from tests.test_knowledge import OLLAMA, ollama_reply


def test_rich_rules_join_the_system_message_and_plain_adds_nothing():
    history = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]
    out = answer_style.with_style(history, "rich")
    assert out[0]["content"].startswith("Be brief.\n\n") and "Markdown table" in out[0]["content"]
    assert answer_style.with_style(history, "plain") is history
    assert answer_style.with_style([{"role": "user", "content": "hi"}], "rich")[0]["role"] == "system"


@respx.mock
def test_chats_get_the_rules_by_default_and_the_setting_turns_them_off(client):
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    assert client.patch("/api/settings", json={"chat.answer_style": "rich"}).status_code == 200
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "a:1b"})
    client.post(f"{url}/messages", json={"content": "5070 or 5070 Ti?"})
    assert "Comparing two or more things" in json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    client.patch("/api/settings", json={"chat.answer_style": "plain"})
    client.post(f"{url}/messages", json={"content": "again"})
    assert "Comparing" not in json.dumps(json.loads(route.calls[-1].request.content)["messages"])
    assert client.patch("/api/settings", json={"chat.answer_style": "fancy"}).status_code == 400
