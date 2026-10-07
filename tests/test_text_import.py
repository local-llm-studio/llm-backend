"""Import of this app's Markdown and HTML files (Export, chat_logs and Share)."""

import respx

from app.services.text_import import parse_html, parse_markdown
from tests.test_files_share import chat_with

ANSWER = "Here is code:\n\n```python\nprint('hi')\n```\n\n- one\n- **two**\n\nSee [docs](https://example.com)."


def imported(client, content, filename):
    r = client.post("/api/import", params={"filename": filename}, content=content.encode("utf-8")).json()
    return r


def latest_chat(client):
    return client.get(f"/api/chats/{client.get('/api/chats').json()[0]['id']}").json()


@respx.mock
def test_export_markdown_round_trip(client):
    chat = chat_with(client, ("ສະບາຍດີ\n\n---\n\nnot a separator", ANSWER), ("two", "second"), system="Be brief.")
    md = client.get(f"/api/chats/{chat['id']}/export", params={"format": "md"}).json()["content"]
    client.delete(f"/api/chats/{chat['id']}")

    assert imported(client, md, "chat.md") == {"imported": 1, "skipped": 0}
    back = latest_chat(client)
    assert back["title"] == chat["title"] and back["system_prompt"] == "Be brief."
    assert [(m["role"], m["content"]) for m in back["messages"]] == [
        ("user", "ສະບາຍດີ\n\n---\n\nnot a separator"),
        ("assistant", ANSWER),
        ("user", "two"),
        ("assistant", "second"),
    ]
    assert back["messages"][1]["model"] == "m"
    assert imported(client, md, "chat.md") == {"imported": 0, "skipped": 1}  # same file twice


@respx.mock
def test_share_markdown_round_trip_without_other_versions(client):
    chat = chat_with(client, ("q", "first answer"))
    respx.post("http://localhost:11434/api/chat").respond(
        text='{"message":{"content":"second answer"},"done":false}\n{"done":true}\n'
    )
    client.post(f"/api/messages/{chat['messages'][1]['id']}/regenerate")
    opts = {"format": "md", "include_versions": True, "include_system": False, "show_meta": True, "redact": False}
    md = client.post(f"/api/chats/{chat['id']}/share", json=opts).json()["content"]
    assert "_Other version 1_" in md
    imported(client, md, "shared.md")
    back = latest_chat(client)
    assert [(m["role"], m["content"], m["model"]) for m in back["messages"]] == [
        ("user", "q", None),
        ("assistant", "second answer", "m"),
    ]


@respx.mock
def test_share_html_round_trip(client):
    chat = chat_with(client, ("<b>not bold</b> & ok", ANSWER), system="Sys")
    opts = {"format": "html", "include_system": True, "show_meta": True, "redact": False}
    page = client.post(f"/api/chats/{chat['id']}/share", json=opts).json()["content"]
    assert imported(client, page, "shared.html") == {"imported": 1, "skipped": 0}
    back = latest_chat(client)
    assert back["system_prompt"] == "Sys"
    user, answer = back["messages"]
    assert user["content"] == "<b>not bold</b> & ok"  # stored as text, never as markup
    assert "```python\nprint('hi')\n```" in answer["content"]
    assert "- one\n- **two**" in answer["content"]
    assert "[docs](https://example.com)" in answer["content"]
    assert answer["model"] == "m"


def test_plain_labels_and_garbage():
    flat = parse_markdown("# T\n\n**You**\n\nhello\n\n---\n\n**AI**\n\nhi\n\n---\n")
    assert [(m["role"], m["content"]) for m in flat["msgs"]] == [("user", "hello"), ("assistant", "hi")]
    try:
        parse_html("<html><body><p>no chat here</p></body></html>")
    except Exception as e:
        assert getattr(e, "code", "") == "IMPORT_NOT_A_CHAT"
    else:
        raise AssertionError("expected IMPORT_NOT_A_CHAT")
