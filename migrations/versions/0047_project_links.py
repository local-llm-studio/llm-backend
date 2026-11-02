"""Linked projects: a project's chats also use the linked projects' memories, summaries and documents.

Revision ID: 0047
Revises: 0046
Create Date: 2026-11-02
"""

from alembic import op

revision = "0047"
down_revision = "0046"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE chat_folders ADD COLUMN links_json TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE chat_folders DROP COLUMN links_json")
