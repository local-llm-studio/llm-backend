"""Initial schema for all phases, FTS5 trigram search and sync triggers.

Revision ID: 0001
Revises:
Create Date: 2026-10-07
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# Plain SQL so CHECK constraints, FTS5 virtual tables and triggers are explicit.
TABLES = [
    """
    CREATE TABLE chats (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL DEFAULT 'chat' CHECK (kind IN ('chat','compare')),
        title TEXT NOT NULL DEFAULT '',
        system_prompt TEXT NOT NULL DEFAULT '',
        provider TEXT,
        model TEXT,
        params_json TEXT NOT NULL DEFAULT '{}',
        summary TEXT,
        active_leaf_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
        parent_chat_id TEXT REFERENCES chats(id) ON DELETE SET NULL,
        branched_from_message_id TEXT,
        pinned BOOLEAN NOT NULL DEFAULT 0,
        created_at DATETIME NOT NULL,
        updated_at DATETIME NOT NULL
    )
    """,
    """
    CREATE TABLE messages (
        id TEXT PRIMARY KEY,
        chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
        parent_id TEXT REFERENCES messages(id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK (role IN ('system','user','assistant','tool')),
        content TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'complete'
            CHECK (status IN ('streaming','complete','stopped','error','interrupted')),
        model TEXT,
        provider TEXT,
        duration_ms INTEGER,
        tokens_per_sec REAL,
        rating INTEGER CHECK (rating IN (-1, 1)),
        error_code TEXT,
        compare_group_id TEXT,
        created_at DATETIME NOT NULL
    )
    """,
    "CREATE INDEX ix_messages_chat_id ON messages (chat_id)",
    "CREATE INDEX ix_messages_parent_id ON messages (parent_id)",
    "CREATE INDEX ix_messages_status ON messages (status)",
    "CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE)",
    """
    CREATE TABLE chat_tags (
        chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
        tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
        PRIMARY KEY (chat_id, tag_id)
    )
    """,
    "CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)",
    # Phase 5 (RAG)
    """
    CREATE TABLE documents (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL, created_at DATETIME NOT NULL
    )
    """,
    """
    CREATE TABLE chunks (
        id TEXT PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,
        text TEXT NOT NULL
    )
    """,
    "CREATE INDEX ix_chunks_document_id ON chunks (document_id)",
    # Phase 6 (agent audit log)
    """
    CREATE TABLE tool_calls (
        id TEXT PRIMARY KEY,
        chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
        message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
        tool TEXT NOT NULL,
        args_json TEXT NOT NULL DEFAULT '{}',
        tier TEXT NOT NULL CHECK (tier IN ('T0','T1','T2','T3')),
        status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN
            ('pending','approved','denied','expired','running','done','failed','cancelled')),
        decision TEXT CHECK (decision IN ('user','policy')),
        decided_at DATETIME,
        result_summary TEXT,
        duration_ms INTEGER,
        created_at DATETIME NOT NULL
    )
    """,
    "CREATE INDEX ix_tool_calls_chat_id ON tool_calls (chat_id)",
]

# Full-text search. Thai and Lao have no spaces between words, so use the trigram tokenizer
# (SQLite 3.34+). Messages are indexed only once they stop streaming, so each streamed chunk
# does not rewrite the index.
FTS = [
    """
    CREATE VIRTUAL TABLE messages_fts USING fts5(
        content, message_id UNINDEXED, chat_id UNINDEXED, tokenize='trigram'
    )
    """,
    "CREATE VIRTUAL TABLE chats_fts USING fts5(title, chat_id UNINDEXED, tokenize='trigram')",
    """
    CREATE TRIGGER messages_fts_ai AFTER INSERT ON messages BEGIN
        INSERT INTO messages_fts (content, message_id, chat_id)
        SELECT new.content, new.id, new.chat_id
        WHERE new.status != 'streaming' AND new.role IN ('user','assistant');
    END
    """,
    """
    CREATE TRIGGER messages_fts_au AFTER UPDATE OF content, status ON messages BEGIN
        DELETE FROM messages_fts WHERE message_id = old.id;
        INSERT INTO messages_fts (content, message_id, chat_id)
        SELECT new.content, new.id, new.chat_id
        WHERE new.status != 'streaming' AND new.role IN ('user','assistant');
    END
    """,
    """
    CREATE TRIGGER messages_fts_ad AFTER DELETE ON messages BEGIN
        DELETE FROM messages_fts WHERE message_id = old.id;
    END
    """,
    """
    CREATE TRIGGER chats_fts_ai AFTER INSERT ON chats BEGIN
        INSERT INTO chats_fts (title, chat_id) VALUES (new.title, new.id);
    END
    """,
    """
    CREATE TRIGGER chats_fts_au AFTER UPDATE OF title ON chats BEGIN
        UPDATE chats_fts SET title = new.title WHERE chat_id = old.id;
    END
    """,
    """
    CREATE TRIGGER chats_fts_ad AFTER DELETE ON chats BEGIN
        DELETE FROM chats_fts WHERE chat_id = old.id;
    END
    """,
]

DROP = [
    "DROP TRIGGER IF EXISTS chats_fts_ad",
    "DROP TRIGGER IF EXISTS chats_fts_au",
    "DROP TRIGGER IF EXISTS chats_fts_ai",
    "DROP TRIGGER IF EXISTS messages_fts_ad",
    "DROP TRIGGER IF EXISTS messages_fts_au",
    "DROP TRIGGER IF EXISTS messages_fts_ai",
    "DROP TABLE IF EXISTS chats_fts",
    "DROP TABLE IF EXISTS messages_fts",
    "DROP TABLE IF EXISTS tool_calls",
    "DROP TABLE IF EXISTS chunks",
    "DROP TABLE IF EXISTS documents",
    "DROP TABLE IF EXISTS settings",
    "DROP TABLE IF EXISTS chat_tags",
    "DROP TABLE IF EXISTS tags",
    "DROP TABLE IF EXISTS messages",
    "DROP TABLE IF EXISTS chats",
]


def upgrade() -> None:
    for sql in TABLES + FTS:
        op.execute(sql)


def downgrade() -> None:
    for sql in DROP:
        op.execute(sql)
