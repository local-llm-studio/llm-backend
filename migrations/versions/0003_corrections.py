"""Answer review: corrected answers the model learns from, and per-chat use of them.

- corrections: a question with the answer the user says is right. The text is copied, so a
  correction survives when its chat is deleted (message_id/chat_id become NULL).
- chats.use_corrections: whether replies in this chat see matching corrections (default on).
- messages.corrections_used: how many corrections were given to the model for this reply.

Plain SQL (no batch mode) so the FTS triggers and CHECK constraints on chats/messages stay.

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-08
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE corrections (
            id TEXT PRIMARY KEY,
            message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
            chat_id TEXT REFERENCES chats(id) ON DELETE SET NULL,
            question TEXT NOT NULL,
            original_answer TEXT NOT NULL DEFAULT '',
            corrected_answer TEXT NOT NULL,
            kind TEXT NOT NULL DEFAULT 'wrong_answer'
                CHECK (kind IN ('wrong_answer','wrong_translation','other')),
            note TEXT NOT NULL DEFAULT '',
            enabled BOOLEAN NOT NULL DEFAULT 1,
            model TEXT,
            provider TEXT,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        )
        """
    )
    op.execute("CREATE UNIQUE INDEX ix_corrections_message_id ON corrections (message_id) WHERE message_id IS NOT NULL")
    op.execute("CREATE INDEX ix_corrections_chat_id ON corrections (chat_id)")
    op.execute("ALTER TABLE chats ADD COLUMN use_corrections BOOLEAN NOT NULL DEFAULT 1")
    op.execute("ALTER TABLE messages ADD COLUMN corrections_used INTEGER")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN corrections_used")
    op.execute("ALTER TABLE chats DROP COLUMN use_corrections")
    op.execute("DROP TABLE corrections")
