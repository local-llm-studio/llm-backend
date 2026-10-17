"""A Thai or Lao question gets a rule to answer in that language (small models drift to English)."""

import json

import respx

from app.services import reply_language
from tests.test_knowledge import OLLAMA, ollama_reply


def test_detects_thai_and_lao_script_only():
    assert reply_language.detect("บอกให้เปลี่ยน") == "th"
    assert reply_language.detect("ບອກໃຫ້ປ່ຽນ") == "lo"
    assert reply_language.detect("ช่วยแปล hello world หน่อย") == "th"
    assert reply_language.detect("What is 5070 Ti?") is None
    assert reply_language.detect("1234 !!") is None
    assert reply_language.detect("explain this code: x = 'ก'") is None  # one Thai letter in English


def test_the_rule_goes_last_in_the_system_message():
    history = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "ไม่แล้ว"}]
    out = reply_language.with_language(history, "ไม่แล้ว")
    assert out[0]["content"].startswith("Be brief.\n\n") and out[0]["content"].endswith(
        "Always answer in Thai, the language the user wrote in, even if earlier answers were in another language."
    )
    assert reply_language.with_language(history, "hello") is history
    assert reply_language.with_language([{"role": "user", "content": "ສະບາຍດີ"}], "ສະບາຍດີ")[0]["content"].startswith(
        "Always answer in Lao"
    )


@respx.mock
def test_a_thai_question_in_a_chat_gets_the_rule_and_an_english_one_does_not(client):
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    client.patch(url, json={"provider": "ollama", "model": "a:1b"})
    client.post(f"{url}/messages", json={"content": "บอกให้เปลี่ยน"})
    system = json.loads(route.calls[-1].request.content)["messages"][0]
    assert system["role"] == "system"
    assert system["content"].endswith("even if earlier answers were in another language.")
    assert "answer in Thai" in system["content"]
    client.post(f"{url}/messages", json={"content": "and in English?"})
    assert "Always answer in" not in json.dumps(json.loads(route.calls[-1].request.content)["messages"])
