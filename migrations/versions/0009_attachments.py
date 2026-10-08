"""Attachments (Phase 7 item 32): files and images added to a message.

Files are stored once per content as DATA_DIR/attachments/<sha256><ext>. `message_id` is NULL
while the file waits in the composer; it is set when the message is sent. `text` keeps the
extracted text of documents so it is not parsed again for every reply.

Revision ID: 0009
Revises: 0008
Create Date: 2026-10-08
"""

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE attachments (
            id TEXT PRIMARY KEY,
            message_id TEXT REFERENCES messages(id) ON DELETE CASCADE,
            kind TEXT NOT NULL CHECK (kind IN ('image','document')),
            filename TEXT NOT NULL,
            mime TEXT NOT NULL,
            size INTEGER NOT NULL,
            path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            text TEXT,
            created_at DATETIME NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX ix_attachments_message_id ON attachments (message_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS attachments")
