"""Knowledge page: document status and embedding info, per-chat switch, sources on replies.

Vectors are not in app.db (they live in DATA_DIR/knowledge/vectors.db with sqlite-vec), so
this migration runs without the rag extra. Plain ALTER TABLE, as in 0002-0004.

Revision ID: 0005
Revises: 0004
Create Date: 2026-10-08
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

DOCUMENT_COLUMNS = [
    ("status", "TEXT NOT NULL DEFAULT 'ready' CHECK (status IN ('indexing','ready','error'))"),
    ("error_json", "TEXT"),
    ("size_bytes", "INTEGER"),
    ("mime", "TEXT"),
    ("chunk_count", "INTEGER NOT NULL DEFAULT 0"),
    ("embed_provider", "TEXT"),
    ("embed_model", "TEXT"),
    ("dims", "INTEGER"),
]


def upgrade() -> None:
    for name, spec in DOCUMENT_COLUMNS:
        op.execute(f"ALTER TABLE documents ADD COLUMN {name} {spec}")
    op.execute("ALTER TABLE chats ADD COLUMN use_knowledge BOOLEAN NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE messages ADD COLUMN sources_json TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN sources_json")
    op.execute("ALTER TABLE chats DROP COLUMN use_knowledge")
    for name, _ in reversed(DOCUMENT_COLUMNS):
        op.execute(f"ALTER TABLE documents DROP COLUMN {name}")
