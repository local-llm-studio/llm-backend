"""Temporary chats (PHASE12.md item 94): chats.temporary.

A temporary chat is not listed, searched or saved to files, uses no memories, and is deleted
when the user leaves it and at app start.

Revision ID: 0028
Revises: 0027
Create Date: 2026-10-17
"""

from alembic import op

revision = "0028"
down_revision = "0027"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE chats ADD COLUMN temporary BOOLEAN NOT NULL DEFAULT 0")


def downgrade() -> None:
    op.execute("DELETE FROM chats WHERE temporary = 1")
    op.execute("ALTER TABLE chats DROP COLUMN temporary")
