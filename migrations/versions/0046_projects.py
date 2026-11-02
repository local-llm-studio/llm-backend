"""Projects: an emoji, what new chats start with, a summary, and memories of one project.

Revision ID: 0046
Revises: 0045
Create Date: 2026-11-02
"""

from alembic import op

revision = "0046"
down_revision = "0045"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE chat_folders ADD COLUMN icon TEXT NOT NULL DEFAULT ''")
    op.execute("ALTER TABLE chat_folders ADD COLUMN defaults_json TEXT")
    op.execute("ALTER TABLE chat_folders ADD COLUMN summary TEXT")
    op.execute("ALTER TABLE chat_folders ADD COLUMN summary_at DATETIME")
    op.execute("ALTER TABLE memories ADD COLUMN project_id TEXT")
    op.execute("CREATE INDEX ix_memories_project_id ON memories (project_id)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_memories_project_id")
    op.execute("ALTER TABLE memories DROP COLUMN project_id")
    op.execute("ALTER TABLE chat_folders DROP COLUMN summary_at")
    op.execute("ALTER TABLE chat_folders DROP COLUMN summary")
    op.execute("ALTER TABLE chat_folders DROP COLUMN defaults_json")
    op.execute("ALTER TABLE chat_folders DROP COLUMN icon")
