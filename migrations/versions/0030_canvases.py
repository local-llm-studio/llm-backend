"""Canvas (PHASE12.md item 96): a document or code being edited beside a chat, with versions.

Revision ID: 0030
Revises: 0029
Create Date: 2026-10-17
"""

from alembic import op

revision = "0030"
down_revision = "0029"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE canvases (
            id TEXT PRIMARY KEY,
            chat_id TEXT REFERENCES chats(id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            language TEXT NOT NULL DEFAULT '',
            versions_json TEXT NOT NULL DEFAULT '[]',
            created_at TIMESTAMP NOT NULL,
            updated_at TIMESTAMP NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX ix_canvases_chat ON canvases (chat_id)")


def downgrade() -> None:
    op.execute("DROP TABLE canvases")
