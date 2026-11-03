from sqlalchemy import inspect, text

from app.db import make_engine, migrate, recover_interrupted

TABLES = {"chats", "messages", "tags", "chat_tags", "settings", "documents", "chunks", "tool_calls", "corrections"}


def _setup(tmp_path):
    db = tmp_path / "app.db"
    migrate(db, tmp_path / "backups")
    return db, make_engine(db)


def _chat(conn, cid="c1", title="Test chat"):
    conn.execute(
        text("INSERT INTO chats (id, title, created_at, updated_at) VALUES (:id, :t, '2026-01-01', '2026-01-01')"),
        {"id": cid, "t": title},
    )


def _msg(conn, mid, content, status="complete", parent=None, chat="c1", role="user"):
    conn.execute(
        text(
            "INSERT INTO messages (id, chat_id, parent_id, role, content, status, created_at) "
            "VALUES (:id, :c, :p, :r, :t, :s, '2026-01-01')"
        ),
        {"id": mid, "c": chat, "p": parent, "r": role, "t": content, "s": status},
    )


def _search(conn, q):
    rows = conn.execute(text("SELECT message_id FROM messages_fts WHERE messages_fts MATCH :q"), {"q": q})
    return [r[0] for r in rows]


def test_migration_creates_schema(tmp_path):
    _, engine = _setup(tmp_path)
    names = set(inspect(engine).get_table_names())
    assert TABLES <= names
    assert {"messages_fts", "chats_fts"} <= names


def test_fresh_db_needs_no_backup_and_rerun_is_noop(tmp_path):
    db = tmp_path / "app.db"
    assert migrate(db, tmp_path / "backups") is None
    assert migrate(db, tmp_path / "backups") is None


def test_backup_before_migrating_existing_db(tmp_path):
    db = tmp_path / "app.db"
    db.write_bytes(b"")  # an existing (empty, unversioned) database is behind head
    backup = migrate(db, tmp_path / "backups")
    assert backup and (tmp_path / "backups").exists()


def test_fts_thai_and_lao_substrings(tmp_path):
    _, engine = _setup(tmp_path)
    with engine.begin() as conn:
        _chat(conn)
        _msg(conn, "m1", "ทดสอบภาษาไทยในข้อความ")
        _msg(conn, "m2", "ສະບາຍດີ ພາສາລາວ")
        _msg(conn, "m3", "hello world")
        assert _search(conn, '"ภาษาไทย"') == ["m1"]
        assert _search(conn, '"ພາສາ"') == ["m2"]
        assert _search(conn, '"llo wor"') == ["m3"]


def test_fts_skips_streaming_until_complete(tmp_path):
    _, engine = _setup(tmp_path)
    with engine.begin() as conn:
        _chat(conn)
        _msg(conn, "a1", "partial answer", status="streaming", role="assistant")
        assert _search(conn, '"partial"') == []
        conn.execute(text("UPDATE messages SET content='partial answer done', status='complete' WHERE id='a1'"))
        assert _search(conn, '"answer done"') == ["a1"]
        conn.execute(text("DELETE FROM messages WHERE id='a1'"))
        assert _search(conn, '"answer"') == []


def test_chat_title_fts_and_cascade(tmp_path):
    _, engine = _setup(tmp_path)
    with engine.begin() as conn:
        _chat(conn, title="แปลจดหมายเป็นภาษาลาว")
        _msg(conn, "m1", "root message")
        _msg(conn, "m2", "child message", parent="m1", role="assistant")
        rows = conn.execute(text("SELECT chat_id FROM chats_fts WHERE chats_fts MATCH '\"จดหมาย\"'")).all()
        assert [r[0] for r in rows] == ["c1"]
        conn.execute(text("DELETE FROM chats WHERE id='c1'"))
        assert conn.execute(text("SELECT count(*) FROM messages")).scalar() == 0
        assert conn.execute(text("SELECT count(*) FROM messages_fts")).scalar() == 0
        assert conn.execute(text("SELECT count(*) FROM chats_fts")).scalar() == 0


def test_recover_interrupted(tmp_path):
    _, engine = _setup(tmp_path)
    with engine.begin() as conn:
        _chat(conn)
        _msg(conn, "a1", "cut off", status="streaming", role="assistant")
    assert recover_interrupted(engine) == 1
    with engine.connect() as conn:
        assert conn.execute(text("SELECT status FROM messages WHERE id='a1'")).scalar() == "interrupted"


def test_0003_upgrade_keeps_data_and_fts_and_downgrades(tmp_path):
    from alembic import command

    from app.db import alembic_config

    db = tmp_path / "app.db"
    cfg = alembic_config(db)
    command.upgrade(cfg, "0002")
    engine = make_engine(db)
    with engine.begin() as conn:
        _chat(conn)
        _msg(conn, "m1", "ข้อความก่อนอัปเกรด")
    engine.dispose()

    assert migrate(db, tmp_path / "backups")  # existing database: backed up first
    engine = make_engine(db)
    with engine.begin() as conn:
        assert conn.execute(text("SELECT use_corrections FROM chats")).scalar() == 1
        _msg(conn, "m2", "ข้อความหลังอัปเกรด")
        assert _search(conn, '"ความหลัง"') == ["m2"]  # FTS triggers on messages still work
        conn.execute(
            text(
                "INSERT INTO corrections (id, message_id, chat_id, question, corrected_answer, created_at, updated_at) "
                "VALUES ('k1', 'm1', 'c1', 'q', 'a', '2026-01-01', '2026-01-01')"
            )
        )
        conn.execute(text("UPDATE chats SET active_leaf_id = NULL"))
        conn.execute(text("DELETE FROM chats WHERE id = 'c1'"))
        assert conn.execute(text("SELECT message_id, chat_id FROM corrections")).one() == (None, None)
    engine.dispose()

    command.downgrade(cfg, "0002")
    engine = make_engine(db)
    assert "corrections" not in set(inspect(engine).get_table_names())
    engine.dispose()


def test_prompt_library_removed(tmp_path, client):
    # 0013 drops the prompt templates; their API is gone too
    _, engine = _setup(tmp_path)
    assert "prompt_templates" not in inspect(engine).get_table_names()
    assert client.get("/api/templates").status_code in (404, 405)


def test_a_database_that_ran_the_first_0049_gets_its_missing_columns(tmp_path):
    import sqlite3

    from app.db import migrate

    db = tmp_path / "app.db"
    migrate(db, tmp_path / "backups")
    con = sqlite3.connect(db)
    # as the first 0049 left it: no use_notes, no note emoji (and 0050 ran after it)
    con.execute("ALTER TABLE chats DROP COLUMN use_notes")
    con.execute("ALTER TABLE project_notes DROP COLUMN icon")
    # and none of the later ones
    con.execute("DROP INDEX ix_agent_tasks_project_id")
    con.execute("ALTER TABLE agent_tasks DROP COLUMN project_id")
    con.execute("UPDATE alembic_version SET version_num = '0050'")
    con.commit()
    con.close()
    migrate(db, tmp_path / "backups")
    con = sqlite3.connect(db)
    assert "use_notes" in [r[1] for r in con.execute("pragma table_info(chats)")]
    assert "icon" in [r[1] for r in con.execute("pragma table_info(project_notes)")]
    assert con.execute("select version_num from alembic_version").fetchone() == ("0052",)
    con.close()
    migrate(db, tmp_path / "backups")  # nothing left to do: no error
