"""Long-term memory (Phase 7 item 36): facts saved only with the user's approval.

- memories: the facts; `tags` is a JSON list.
- chats.use_memory: per-chat switch (on by default).
- messages.memory_proposals: facts the model suggested in that reply (JSON list), waiting for
  the user's Accept or Reject. Nothing is ever saved as a memory without that click.

Revision ID: 0008
Revises: 0007
Create Date: 2026-10-08
"""

from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE memories (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            enabled BOOLEAN NOT NULL DEFAULT 1,
            source_chat_id TEXT REFERENCES chats(id) ON DELETE SET NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        )
        """
    )
    op.execute("ALTER TABLE chats ADD COLUMN use_memory BOOLEAN NOT NULL DEFAULT 1")
    op.execute("ALTER TABLE messages ADD COLUMN memory_proposals TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN memory_proposals")
    op.execute("ALTER TABLE chats DROP COLUMN use_memory")
    op.execute("DROP TABLE IF EXISTS memories")
