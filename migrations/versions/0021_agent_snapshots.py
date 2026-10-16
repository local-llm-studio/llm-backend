"""Agent snapshots for undo (Phase 10 item 73, threat model T-11 / T-14).

- agent_snapshots: one row per finished T2 tool call (create/write/edit, copy, move/rename):
  what it changed, the old content's file under DATA_DIR/agent/snapshots (or NULL: there was
  none, or it was pruned), the SHA-256 of the result (undo is refused when the file changed
  since), and when it was undone.

Revision ID: 0021
Revises: 0020
Create Date: 2026-10-16
"""

from alembic import op

revision = "0021"
down_revision = "0020"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE agent_snapshots (
            id TEXT PRIMARY KEY,
            call_id TEXT NOT NULL UNIQUE REFERENCES tool_calls(id) ON DELETE CASCADE,
            chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            tool TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('content','move','copy')),
            path TEXT NOT NULL,
            other_path TEXT,
            existed BOOLEAN NOT NULL DEFAULT 0,
            stored TEXT,
            bytes INTEGER NOT NULL DEFAULT 0,
            after_sha256 TEXT,
            created_at TIMESTAMP NOT NULL,
            undone_at TIMESTAMP
        )
        """
    )
    op.execute("CREATE INDEX ix_agent_snapshots_chat_id ON agent_snapshots (chat_id)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_agent_snapshots_chat_id")
    op.execute("DROP TABLE agent_snapshots")
