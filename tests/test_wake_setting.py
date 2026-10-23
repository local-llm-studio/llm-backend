"""The wake phrase setting (PHASE13.md item 110, rule V-1)."""


def test_wake_word_is_off_by_default_and_the_phrase_is_checked(client):
    values = client.get("/api/settings").json()["values"]
    assert values["voice.wake_word"] is False and values["voice.wake_phrase"] == "Hey"
    assert client.patch("/api/settings", json={"voice.wake_word": True}).status_code == 200
    r = client.patch("/api/settings", json={"voice.wake_phrase": "  Hey   Studio "})
    assert r.json()["values"]["voice.wake_phrase"] == "Hey Studio"
    for bad in ("", "   ", "x" * 41, 5):
        assert client.patch("/api/settings", json={"voice.wake_phrase": bad}).status_code == 400, bad
    # off stays off: it is a saved setting, read again at every start
    client.patch("/api/settings", json={"voice.wake_word": False})
    assert client.get("/api/settings").json()["values"]["voice.wake_word"] is False


def test_several_wake_phrases_separated_by_commas(client):
    r = client.patch("/api/settings", json={"voice.wake_phrase": " Hello ,ສະບາຍດີ, hello, Hello "})
    assert r.json()["values"]["voice.wake_phrase"] == "Hello, ສະບາຍດີ, hello"  # the same phrase once
    for bad in (",", ", ,", "a, b, c, d, e, f", "ok, " + "x" * 41):
        assert client.patch("/api/settings", json={"voice.wake_phrase": bad}).status_code == 400, bad


def test_own_close_phrases_are_a_comma_list_that_may_be_empty(client):
    assert client.get("/api/settings").json()["values"]["voice.close_phrases"] == ""
    r = client.patch("/api/settings", json={"voice.close_phrases": " ໄປກ່ອນ , see  you,ໄປກ່ອນ"})
    assert r.json()["values"]["voice.close_phrases"] == "ໄປກ່ອນ, see you"
    assert client.patch("/api/settings", json={"voice.close_phrases": ""}).json()["values"]["voice.close_phrases"] == ""
    for bad in (", ".join(f"p{i}" for i in range(11)), "x" * 41, 3):
        assert client.patch("/api/settings", json={"voice.close_phrases": bad}).status_code == 400, bad


def test_the_wake_chat_is_remembered_and_checked(client):
    assert client.get("/api/settings").json()["values"]["voice.wake_chat"] == ""
    chat = client.post("/api/chats").json()["id"]
    assert client.patch("/api/settings", json={"voice.wake_chat": chat}).json()["values"]["voice.wake_chat"] == chat
    assert client.patch("/api/settings", json={"voice.wake_chat": "../etc"}).status_code == 400
