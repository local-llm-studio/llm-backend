"""Search across chats, including Thai and Lao substrings (no spaces between words)."""

from sqlmodel import Session

from app.models import Chat, Message
from app.services.search import MARK_END, MARK_START


def seed(engine):
    with Session(engine) as s:
        a = Chat(title="แปลจดหมายเป็นภาษาลาว")
        b = Chat(title="SQLite index")
        s.add_all([a, b])
        s.flush()
        s.add_all(
            [
                Message(chat_id=a.id, role="user", content="ช่วยแปลจดหมายฉบับนี้เป็นภาษาลาวให้หน่อย"),
                Message(chat_id=a.id, role="assistant", content="ສະບາຍດີ ຂ້ອຍຈະແປໃຫ້ທ່ານ"),
                Message(chat_id=b.id, role="user", content="What is a good SQLite index? 100% sure_case"),
                Message(chat_id=b.id, role="assistant", content="streaming text", status="streaming"),
            ]
        )
        s.commit()
        return a.id, b.id


def test_thai_lao_and_english_substrings(client):
    from app.db import get_engine

    a, b = seed(get_engine())
    thai = client.get("/api/search", params={"q": "จดหมายฉบับ"}).json()
    assert [(r["chat_id"], r["role"]) for r in thai] == [(a, "user")]
    assert f"{MARK_START}จดหมายฉบับ{MARK_END}" in thai[0]["snippet"]

    lao = client.get("/api/search", params={"q": "ຈະແປ"}).json()
    assert [(r["chat_id"], r["role"]) for r in lao] == [(a, "assistant")]

    title = client.get("/api/search", params={"q": "ภาษาลาว"}).json()
    assert title[0]["message_id"] is None and title[0]["chat_id"] == a  # title hit comes first

    assert [r["chat_id"] for r in client.get("/api/search", params={"q": "sqlite INDEX"}).json()][0] == b


def test_short_queries_and_special_characters(client):
    from app.db import get_engine

    a, b = seed(get_engine())
    two = client.get("/api/search", params={"q": "ສະ"}).json()
    assert [r["chat_id"] for r in two] == [a]
    assert MARK_START in two[0]["snippet"]
    # LIKE wildcards and FTS syntax in the query are treated as plain text
    assert [r["chat_id"] for r in client.get("/api/search", params={"q": "0%"}).json()] == [b]
    assert client.get("/api/search", params={"q": "e_c"}).json() != []
    assert client.get("/api/search", params={"q": 'NEAR("a" "b") OR *'}).json() == []
    assert client.get("/api/search", params={"q": '"'}).json() == []


def test_streaming_messages_are_not_indexed(client):
    from app.db import get_engine

    seed(get_engine())
    assert client.get("/api/search", params={"q": "streaming text"}).json() == []
    assert client.get("/api/search", params={"q": "  "}).json() == []
