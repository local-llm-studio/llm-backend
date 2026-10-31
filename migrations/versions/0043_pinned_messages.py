"""Pinned messages: shown in a strip at the top of their chat.

Revision ID: 0043
Revises: 0042
Create Date: 2026-10-31
"""

from alembic import op

revision = "0043"
down_revision = "0042"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN pinned BOOLEAN NOT NULL DEFAULT 0")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN pinned")
