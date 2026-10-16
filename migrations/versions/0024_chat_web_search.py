"""Web search in a chat (PHASE11.md item 83): chats.use_web, off by default.

Revision ID: 0024
Revises: 0023
Create Date: 2026-10-16
"""

from alembic import op

revision = "0024"
down_revision = "0023"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE chats ADD COLUMN use_web BOOLEAN NOT NULL DEFAULT 0")


def downgrade() -> None:
    op.execute("ALTER TABLE chats DROP COLUMN use_web")
