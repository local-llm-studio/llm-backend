"""Agent tasks (Phase 10 item 74): long multi-step work in one folder, like Claude Code.

- agent_tasks: the goal, the folder (inside an allowed root), the model, status, the plan the
  model keeps (update_plan), steps used and the limits, the report (its last answer). Its turns
  live in a hidden chat (kind 'compare', so it is never listed; tool calls and snapshots hang on
  it); the Compare page leaves task chats out.

Revision ID: 0023
Revises: 0022
Create Date: 2026-10-16
"""

from alembic import op

revision = "0023"
down_revision = "0022"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE agent_tasks (
            id TEXT PRIMARY KEY,
            chat_id TEXT NOT NULL UNIQUE REFERENCES chats(id) ON DELETE CASCADE,
            goal TEXT NOT NULL,
            folder TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'running'
                CHECK (status IN ('running','paused','done','failed','stopped')),
            plan_json TEXT NOT NULL DEFAULT '[]',
            steps INTEGER NOT NULL DEFAULT 0,
            max_steps INTEGER NOT NULL,
            max_minutes INTEGER NOT NULL,
            allow_edits BOOLEAN NOT NULL DEFAULT 0,
            report TEXT NOT NULL DEFAULT '',
            error_json TEXT,
            created_at TIMESTAMP NOT NULL,
            started_at TIMESTAMP,
            finished_at TIMESTAMP
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE agent_tasks")
