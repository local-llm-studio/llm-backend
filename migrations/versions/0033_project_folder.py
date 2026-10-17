"""A project's live folder on this PC (PHASE13.md; threat model T-20).

Revision ID: 0033
Revises: 0032
Create Date: 2026-10-17
"""

from alembic import op

revision = "0033"
down_revision = "0032"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE chat_folders ADD COLUMN root_path TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE chat_folders DROP COLUMN root_path")
