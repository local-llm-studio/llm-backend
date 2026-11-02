"""A project's role (its part of the work, which linked projects leave to it); an emoji per note;
and whether a project chat reads the project's notes.

Revision ID: 0049
Revises: 0048
Create Date: 2026-11-02
"""

from alembic import op

revision = "0049"
down_revision = "0048"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE chat_folders ADD COLUMN role TEXT NOT NULL DEFAULT ''")
    op.execute("ALTER TABLE project_notes ADD COLUMN icon TEXT NOT NULL DEFAULT ''")
    op.execute("ALTER TABLE chats ADD COLUMN use_notes BOOLEAN NOT NULL DEFAULT 1")


def downgrade() -> None:
    op.execute("ALTER TABLE chats DROP COLUMN use_notes")
    op.execute("ALTER TABLE project_notes DROP COLUMN icon")
    op.execute("ALTER TABLE chat_folders DROP COLUMN role")
