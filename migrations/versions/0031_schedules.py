"""Scheduled prompts (PHASE12.md item 98; threat model T-18).

Each one runs as a plain chat turn into its own chat while the app is running: no agent tools,
web search only when the schedule says so.

Revision ID: 0031
Revises: 0030
Create Date: 2026-10-17
"""

from alembic import op

revision = "0031"
down_revision = "0030"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE schedules (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            prompt TEXT NOT NULL,
            every TEXT NOT NULL CHECK (every IN ('hourly','daily','weekly')),
            at_time TEXT NOT NULL DEFAULT '08:00',
            weekday INTEGER NOT NULL DEFAULT 0,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            use_web BOOLEAN NOT NULL DEFAULT 1,
            enabled BOOLEAN NOT NULL DEFAULT 1,
            chat_id TEXT REFERENCES chats(id) ON DELETE SET NULL,
            last_run TIMESTAMP,
            last_error TEXT,
            created_at TIMESTAMP NOT NULL
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE schedules")
