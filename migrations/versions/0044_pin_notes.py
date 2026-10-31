"""A note on a pinned message (why it was kept), shown on the Pinned page.

Revision ID: 0044
Revises: 0043
Create Date: 2026-10-31
"""

from alembic import op

revision = "0044"
down_revision = "0043"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN pin_note TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN pin_note")
