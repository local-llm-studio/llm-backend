"""chat_logs files, export/import without duplicates, and the Share export."""

import json

import respx

from app.services.redact import redact

OLLAMA = "http://localhost:11434"


def reply(text):
    lines = [json.dumps({"message": {"content": text}, "done": False}), json.dumps({"done": True})]
    respx.post(f"{OLLAMA}/api/chat").respond(text="\n".join(lines) + "\n")


def chat_with(client, *exchanges, system=""):
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "m", "system_prompt": system})
    for q, a in exchanges:
        reply(a)
        client.post(f"/api/chats/{chat['id']}/messages", json={"content": q})
    return client.get(f"/api/chats/{chat['id']}").json()


def logs(cfg):
    return sorted(p.name for p in cfg.chat_logs_dir.glob("*"))


# --- chat_logs ---------------------------------------------------------------------------


@respx.mock
def test_chat_logs_match_prototype_format_and_follow_deletes(client, cfg):
    chat = chat_with(client, ("สวัสดี", "Hello **there**"))
    date = chat["created_at"][:10]
    assert logs(cfg) == [f"{date}_{chat['id']}.json", f"{date}_{chat['id']}.md"]
    data = json.loads((cfg.chat_logs_dir / f"{date}_{chat['id']}.json").read_text(encoding="utf-8"))
    assert set(data) == {"id", "title", "created", "system", "msgs"}
    assert [(m["role"], m["content"]) for m in data["msgs"]] == [("user", "สวัสดี"), ("assistant", "Hello **there**")]
    assert data["msgs"][1]["model"] == "m" and data["msgs"][1]["provider"] == "ollama" and data["msgs"][1]["meta"]
    md = (cfg.chat_logs_dir / f"{date}_{chat['id']}.md").read_text(encoding="utf-8")
    assert md.startswith("# สวัสดี") and "**AI (m)**" in md

    client.patch(f"/api/chats/{chat['id']}", json={"title": "Renamed"})
    saved = json.loads((cfg.chat_logs_dir / f"{date}_{chat['id']}.json").read_text(encoding="utf-8"))
    assert saved["title"] == "Renamed"

    client.delete(f"/api/chats/{chat['id']}")
    assert logs(cfg) == []


@respx.mock
def test_switch_off_files_then_back_on(client, cfg):
    client.patch("/api/settings", json={"storage.save_to_files": False})
    chat = chat_with(client, ("hi", "ok"))
    assert logs(cfg) == []
    client.patch("/api/settings", json={"storage.save_to_files": True})
    assert len(logs(cfg)) == 2 and chat["id"] in logs(cfg)[0]


# --- export / import ---------------------------------------------------------------------


PROTOTYPE = [
    {
        "id": "lq3x9k",
        "title": "แชตเก่า",
        "created": "2026-01-02T03:04:05.000Z",
        "system": "Be brief",
        "msgs": [
            {"role": "user", "content": "hi", "time": "2026-01-02T03:04:05.000Z"},
            {
                "role": "assistant",
                "content": "hello",
                "model": "llama3",
                "provider": "ollama",
                "time": "2026-01-02T03:04:07.000Z",
                "meta": "ollama · llama3 · 1.2 วินาที",
            },
            {"role": "assistant", "content": "ผิดพลาด: HTTP 500", "error": True, "time": "2026-01-02T03:05:00.000Z"},
        ],
    }
]


def test_import_prototype_twice_does_not_duplicate(client):
    body = json.dumps(PROTOTYPE).encode()
    assert client.post("/api/import", content=body).json() == {"imported": 1, "skipped": 0}
    assert client.post("/api/import", content=body).json() == {"imported": 0, "skipped": 1}
    # a single chat_logs/*.json file from the prototype is recognised as the same chat
    single = json.dumps(PROTOTYPE[0]).encode()
    assert client.post("/api/import", content=single).json() == {"imported": 0, "skipped": 1}
    chats = client.get("/api/chats").json()
    assert len(chats) == 1 and chats[0]["title"] == "แชตเก่า" and chats[0]["system_prompt"] == "Be brief"
    msgs = client.get(f"/api/chats/{chats[0]['id']}").json()["messages"]
    statuses = [(m["role"], m["status"]) for m in msgs]
    assert statuses == [("user", "complete"), ("assistant", "complete"), ("assistant", "error")]


@respx.mock
def test_export_all_and_reimport_into_fresh_app(client, tmp_path):
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    chat = chat_with(client, ("Q", "A1"))
    reply("A2")
    client.post(f"/api/messages/{chat['messages'][1]['id']}/regenerate")
    client.put(f"/api/chats/{chat['id']}/tags", json={"names": ["work"]})
    folder = client.post("/api/folders", json={"name": "ງານລາວ"}).json()
    client.patch(f"/api/chats/{chat['id']}", json={"folder_id": folder["id"]})
    exported = client.get("/api/export/all").json()
    assert exported["filename"].endswith(".json")
    body = exported["content"].encode()

    fresh = Settings(data_dir=tmp_path / "other", port=8765, frontend_dist=tmp_path / "none")
    with TestClient(create_app(fresh, 8765), base_url="http://127.0.0.1:8765") as other:
        assert other.post("/api/import", content=body).json() == {"imported": 1, "skipped": 0}
        assert other.post("/api/import", content=body).json() == {"imported": 0, "skipped": 1}
        detail = other.get(f"/api/chats/{chat['id']}").json()
        assert detail["tags"] == ["work"]
        # the folder is made again (once, though the file was imported twice)
        assert detail["folder_id"] == folder["id"]
        folders = other.get("/api/folders").json()
        assert [(f["id"], f["name"]) for f in folders] == [(folder["id"], "ງານລາວ")]
        assert [m["content"] for m in detail["messages"]] == ["Q", "A2"]
        assert detail["messages"][1]["version"]["count"] == 2


def test_import_rejects_garbage(client):
    for body in (b'{"hello": 1}', b"[1, 2]", b'{"format": "local-llm-studio", "chats": "x"}', b"{bad json"):
        assert client.post("/api/import", content=body).json()["error"]["code"] == "IMPORT_INVALID"
    # Text that is not JSON is read as Markdown; plain notes are not a chat.
    assert client.post("/api/import", content=b"just some notes").json()["error"]["code"] == "IMPORT_NOT_A_CHAT"


@respx.mock
def test_export_single_chat_formats(client):
    chat = chat_with(client, ("hello", "world"))
    md = client.get(f"/api/chats/{chat['id']}/export", params={"format": "md"}).json()
    assert md["filename"] == "hello.md" and "**You**" in md["content"]
    js = json.loads(client.get(f"/api/chats/{chat['id']}/export").json()["content"])
    assert js["format"] == "local-llm-studio" and js["chats"][0]["id"] == chat["id"]


# --- share ------------------------------------------------------------------------------


EVIL = (
    "<script>alert(1)</script> <img src=x onerror=alert(2)> [click](javascript:alert(3)) "
    "![pixel](http://tracker.example/p.png) </section><b>x</b>"
)


@respx.mock
def test_share_html_escapes_everything(client):
    chat = chat_with(client, (EVIL, "```html\n<script>bad()</script>\n```"))
    client.patch(f"/api/chats/{chat['id']}", json={"title": "<script>t()</script>"})
    out = client.post(f"/api/chats/{chat['id']}/share", json={"format": "html"}).json()
    page = out["content"]
    assert out["mime"] == "text/html" and out["filename"].endswith(".html")
    assert "<script" not in page.lower()
    assert "<img" not in page and "<b>x</b>" not in page and "</section><b>" not in page
    assert "&lt;script&gt;" in page and "&lt;img src=x onerror=alert(2)&gt;" in page
    assert 'href="javascript' not in page
    assert 'href="http://tracker.example/p.png"' in page  # the image became a plain link
    assert "Content-Security-Policy" in page and "default-src 'none'" in page
    assert "<link" not in page


@respx.mock
def test_share_options(client):
    question = "Mail me at a.b@example.com or 081-234-5678, ID 1-2345-67890-12-3"
    chat = chat_with(client, (question, "ok"), system="SECRET SYS")
    first_reply = chat["messages"][1]
    reply("second version")
    client.post(f"/api/messages/{first_reply['id']}/regenerate")
    msgs = client.get(f"/api/chats/{chat['id']}").json()["messages"]

    def share(**opts):
        return client.post(f"/api/chats/{chat['id']}/share", json={"format": "md", **opts}).json()["content"]

    default = share()
    assert "SECRET SYS" not in default  # system prompt off by default
    assert "[email hidden]" in default and "[phone hidden]" in default and "[ID hidden]" in default
    assert "a.b@example.com" not in default
    assert "Other version" not in default and "second version" in default
    assert "You ·" in default  # model names and times on by default

    assert "SECRET SYS" in share(include_system=True)
    assert "a.b@example.com" in share(redact=False)
    with_versions = share(include_versions=True)
    assert "Other version 1" in with_versions and "\nok\n" in with_versions
    assert "You ·" not in share(show_meta=False)
    only_answer = share(scope="selected", message_ids=[msgs[1]["id"]])
    body = only_answer.split("\n", 1)[1]  # the title line is the chat title
    assert "second version" in body and "Mail me" not in body
    r = client.post(f"/api/chats/{chat['id']}/share", json={"scope": "selected", "message_ids": []})
    assert r.json()["error"]["code"] == "NOTHING_SELECTED"


def test_redaction_patterns():
    assert redact("x@y.co") == "[email hidden]"
    assert redact("โทร 0812345678 หรือ +66 81 234 5678") == "โทร [phone hidden] หรือ [phone hidden]"
    assert redact("ເບີ 020 5555 1234") == "ເບີ [phone hidden]"
    assert redact("+856 20 5555 1234") == "[phone hidden]"
    assert redact("บัตร 1234567890123 และ 1 2345 67890 12 3") == "บัตร [ID hidden] และ [ID hidden]"
    assert redact("version 3.12, year 2026, port 8765") == "version 3.12, year 2026, port 8765"
