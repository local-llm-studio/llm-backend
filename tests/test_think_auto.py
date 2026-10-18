"""Think "auto": the app decides per question whether the model thinks first (Phase 14)."""

import json

import respx

from app.services import think
from tests.test_knowledge import OLLAMA, ollama_reply


def test_small_talk_is_answered_at_once_and_hard_questions_get_thinking():
    for q in ("hello", "Hi!", "ສະບາຍດີ", "สวัสดีครับ", "thanks", "what time is it in Vientiane?"):
        assert not think.needs_thinking(q), q
    for q in (
        "What is 12,000 * 31 - 8,500?",
        "Compare the RTX 5070 Ti and the 4070 Super for local AI",
        "ช่วยวางแผนเก็บเงินซื้อคอมให้หน่อย",
        "ເປັນຫຍັງທ້ອງຟ້າຈຶ່ງເປັນສີຟ້າ",
        "Why does my Python loop never end?",
        "```python\nprint(1)\n```",
        "x" * 300,
    ):
        assert think.needs_thinking(q), q[:40]


def test_a_spoken_turn_thinks_only_for_arithmetic_or_code():
    assert not think.needs_thinking("Compare these two phones", voice=True)
    assert think.needs_thinking("what is 25 x 4", voice=True)


def test_resolve():
    assert think.resolve("off", "Why?") == "off"
    assert think.resolve(None, "hello") is None  # on: the model's own way
    assert think.resolve("auto", "hello") == "off"
    assert think.resolve("auto", "explain how vaccines work") is None


@respx.mock
def test_an_auto_chat_asks_the_model_not_to_think_for_small_talk_only(client):
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion", "thinking"]})
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "qwen3:8b", "params": {"think": "auto"}})
    assert client.get(url).json()["params"] == {"think": "auto"}
    client.post(f"{url}/messages", json={"content": "hello"})
    assert json.loads(route.calls[-1].request.content).get("think") is False
    client.post(f"{url}/messages", json={"content": "Plan my savings: 6,000,000 kip a month for 12 months"})
    assert "think" not in json.loads(route.calls[-1].request.content)
    # "on" is stored as no param at all
    assert client.patch(url, json={"params": {"think": "on"}}).json()["params"] == {}
    assert client.patch(url, json={"params": {"think": "sometimes"}}).status_code == 400


def test_the_old_think_first_switch_is_kept_as_a_choice(client):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import SettingRow

    with Session(get_engine()) as s:
        s.exec(SettingRow.__table__.delete().where(SettingRow.key == "chat.think_mode"))
        s.merge(SettingRow(key="chat.think_first", value_json="true"))
        s.commit()
    assert client.get("/api/settings").json()["values"]["chat.think_mode"] == "on"
    with Session(get_engine()) as s:
        s.merge(SettingRow(key="chat.think_first", value_json="false"))
        s.commit()
    assert client.get("/api/settings").json()["values"]["chat.think_mode"] == "auto"
