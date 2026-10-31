import json

import respx

from app.services.corrections import similarity
from tests.test_chats_streaming import mock_ollama_reply, new_chat, parse_sse


def ask(client, chat_id, text):
    events = parse_sse(client.post(f"/api/chats/{chat_id}/messages", json={"content": text}).text)
    return events[0][1]["assistant_message"]["id"], events[-1][1]["message"]


@respx.mock
def test_rating_and_queue(client):
    mock_ollama_reply("Paris")
    chat = new_chat(client)
    answer_id, _ = ask(client, chat["id"], "Capital of Laos?")

    m = client.put(f"/api/messages/{answer_id}/rating", json={"rating": -1}).json()
    assert m["rating"] == -1
    queue = client.get("/api/review/queue").json()
    assert [(q["message"]["id"], q["question"]) for q in queue] == [(answer_id, "Capital of Laos?")]

    # A user message cannot be rated; a correction takes the answer off the queue.
    user_id = client.get(f"/api/chats/{chat['id']}").json()["messages"][0]["id"]
    assert client.put(f"/api/messages/{user_id}/rating", json={"rating": 1}).json()["error"]["code"] == "NOT_AN_ANSWER"
    client.post("/api/corrections", json={"message_id": answer_id, "corrected_answer": "Vientiane"})
    assert client.get("/api/review/queue").json() == []
    assert client.put(f"/api/messages/{answer_id}/rating", json={"rating": None}).json()["rating"] is None


@respx.mock
def test_correction_from_answer_is_upserted_and_outlives_chat(client):
    mock_ollama_reply("Paris")
    chat = new_chat(client)
    answer_id, _ = ask(client, chat["id"], "Capital of Laos?")

    c = client.post(
        "/api/corrections",
        json={"message_id": answer_id, "corrected_answer": "Vientiane", "kind": "wrong_answer"},
    ).json()
    assert (c["question"], c["original_answer"], c["corrected_answer"], c["model"]) == (
        "Capital of Laos?",
        "Paris",
        "Vientiane",
        "a:1b",
    )
    detail = client.get(f"/api/chats/{chat['id']}").json()
    assert detail["messages"][1]["correction"]["id"] == c["id"]
    assert detail["messages"][1]["rating"] == -1  # correcting marks the answer as bad

    again = client.post(
        "/api/corrections", json={"message_id": answer_id, "corrected_answer": "Vientiane (ວຽງຈັນ)", "kind": "other"}
    ).json()
    assert again["id"] == c["id"] and again["kind"] == "other"
    assert len(client.get("/api/corrections").json()) == 1

    client.delete(f"/api/chats/{chat['id']}")
    left = client.get("/api/corrections").json()
    assert [(x["question"], x["message_id"], x["chat_id"]) for x in left] == [("Capital of Laos?", None, None)]


def test_manual_correction_patch_search_delete(client):
    missing = client.post("/api/corrections", json={"corrected_answer": "x"}).json()
    assert missing["error"]["code"] == "QUESTION_REQUIRED"
    body = {"question": "ສະບາຍດີ ແປວ່າຫຍັງ", "corrected_answer": "Hello", "kind": "wrong_translation"}
    c = client.post("/api/corrections", json=body).json()
    assert client.get("/api/corrections", params={"q": "ສະບາຍ"}).json()[0]["id"] == c["id"]
    assert client.get("/api/corrections", params={"q": "100%"}).json() == []
    assert client.get("/api/corrections", params={"kind": "other"}).json() == []

    off = client.patch(f"/api/corrections/{c['id']}", json={"enabled": False, "note": "checked"}).json()
    assert (off["enabled"], off["note"]) == (False, "checked")
    assert client.patch(f"/api/corrections/{c['id']}", json={"kind": "bad"}).status_code == 422
    assert client.delete(f"/api/corrections/{c['id']}").json() == {"deleted": c["id"]}
    assert client.delete(f"/api/corrections/{c['id']}").status_code == 404


def test_similarity_handles_lao_thai_and_english():
    assert similarity("Capital of Laos?", "capital of laos") == 1.0
    assert similarity("ນະຄອນຫຼວງຂອງລາວແມ່ນຫຍັງ", "ນະຄອນຫຼວງຂອງລາວ ແມ່ນບ່ອນໃດ") > 0.5
    assert similarity("เมืองหลวงของลาวคืออะไร", "วันนี้อากาศดีไหม") < 0.2
    assert similarity("", "x") == 0.0


@respx.mock
def test_matching_corrections_are_sent_to_the_model(client):
    route = mock_ollama_reply("ok")
    client.post("/api/corrections", json={"question": "What is the capital of Laos?", "corrected_answer": "Vientiane"})
    client.post("/api/corrections", json={"question": "How do I bake bread?", "corrected_answer": "Use yeast."})
    chat = new_chat(client)
    client.patch(f"/api/chats/{chat['id']}", json={"system_prompt": "Be brief."})

    _, done = ask(client, chat["id"], "what is the capital of laos")
    system = json.loads(route.calls[-1].request.content)["messages"][0]
    assert system["role"] == "system" and system["content"].startswith("Be brief.\n\n")
    assert "Correct answer: Vientiane" in system["content"] and "yeast" not in system["content"]
    detail = client.get(f"/api/chats/{chat['id']}").json()
    assert detail["messages"][-1]["corrections_used"] == 1

    # Switched off for this chat: nothing is added.
    assert client.patch(f"/api/chats/{chat['id']}", json={"use_corrections": False}).json()["use_corrections"] is False
    ask(client, chat["id"], "what is the capital of laos")
    sent = json.loads(route.calls[-1].request.content)["messages"]
    assert "Correct answer" not in sent[0]["content"]


@respx.mock
def test_disabled_correction_is_not_used(client):
    route = mock_ollama_reply("ok")
    c = client.post("/api/corrections", json={"question": "capital of laos", "corrected_answer": "Vientiane"}).json()
    client.patch(f"/api/corrections/{c['id']}", json={"enabled": False})
    chat = new_chat(client)
    ask(client, chat["id"], "capital of laos")
    sent = json.loads(route.calls[-1].request.content)["messages"]
    assert sent == [{"role": "user", "content": "capital of laos"}]


@respx.mock
def test_dataset_export_sources_redaction_and_dates(client):
    mock_ollama_reply("Write to me at a@b.com")
    chat = new_chat(client)
    client.patch(f"/api/chats/{chat['id']}", json={"system_prompt": "Be brief."})
    good_id, _ = ask(client, chat["id"], "contact?")
    client.put(f"/api/messages/{good_id}/rating", json={"rating": 1})
    bad_id, _ = ask(client, chat["id"], "Capital of Laos?")
    client.post("/api/corrections", json={"message_id": bad_id, "corrected_answer": "Vientiane, call 020 5555 1234"})

    def export(**body):
        r = client.post("/api/dataset/export", json=body).json()
        return r["count"], [json.loads(line) for line in r["content"].splitlines()]

    count, lines = export(sources=["corrections"])
    assert count == 1
    assert lines[0]["messages"] == [
        {"role": "user", "content": "Capital of Laos?"},
        {"role": "assistant", "content": "Vientiane, call [phone hidden]"},
    ]

    count, lines = export(sources=["thumbs_up"], redact=False, include_system=True)
    assert count == 1
    assert lines[0]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "contact?"},
        {"role": "assistant", "content": "Write to me at a@b.com"},
    ]
    assert export(sources=["thumbs_up"])[1][0]["messages"][-1]["content"] == "Write to me at [email hidden]"

    # A rated-good answer that was later corrected is exported once, from the correction.
    client.put(f"/api/messages/{bad_id}/rating", json={"rating": 1})
    assert export(sources=["corrections", "thumbs_up"])[0] == 2

    assert export(sources=["corrections"], date_from="2000-01-01", date_to="2000-12-31")[0] == 0
    backwards = {"sources": ["corrections"], "date_from": "2026-02-01", "date_to": "2026-01-01"}
    r = client.post("/api/dataset/export", json=backwards)
    assert r.json()["error"]["code"] == "INVALID_DATE_RANGE"
    assert client.post("/api/dataset/export", json={"sources": []}).status_code == 422


@respx.mock
def test_dataset_export_all_chats(client):
    mock_ollama_reply("reply")
    first = new_chat(client)
    client.patch(f"/api/chats/{first['id']}", json={"system_prompt": "Be brief."})
    ask(client, first["id"], "one")
    ask(client, first["id"], "two")
    empty = new_chat(client)  # no messages: skipped
    assert empty["id"]
    run = client.post(
        "/api/compare",
        json={"prompt": "x", "targets": [{"provider": "ollama", "model": "a"}, {"provider": "ollama", "model": "b"}]},
    ).json()
    assert run["id"]  # compare runs are not chats

    r = client.post("/api/dataset/export", json={"sources": ["all_chats"], "include_system": True}).json()
    assert r["count"] == 1
    assert json.loads(r["content"])["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "reply"},
    ]


@respx.mock
def test_pin_a_message_and_unpin_it(client):
    mock_ollama_reply("Paris")
    chat = new_chat(client)
    answer_id, _ = ask(client, chat["id"], "Capital of Laos?")
    user_id = client.get(f"/api/chats/{chat['id']}").json()["messages"][0]["id"]

    assert client.put(f"/api/messages/{user_id}/pin", json={"pinned": True}).json()["pinned"] is True
    messages = client.get(f"/api/chats/{chat['id']}").json()["messages"]
    assert [(m["id"], m["pinned"]) for m in messages] == [(user_id, True), (answer_id, False)]
    listed = client.get("/api/pinned").json()
    assert [(p["message"]["id"], p["chat_id"], p["chat_title"]) for p in listed] == [
        (user_id, chat["id"], "Capital of Laos?")
    ]
    noted = client.put(f"/api/messages/{user_id}/pin", json={"pinned": True, "note": " price list "}).json()
    assert noted["pin_note"] == "price list"
    assert client.get("/api/pinned").json()[0]["message"]["pin_note"] == "price list"
    assert client.put(f"/api/messages/{user_id}/pin", json={"pinned": True}).json()["pin_note"] == "price list"
    assert client.put(f"/api/messages/{user_id}/pin", json={"pinned": False}).json()["pinned"] is False
    assert client.get("/api/pinned").json() == []
    assert client.put("/api/messages/nope/pin", json={"pinned": True}).status_code == 404
