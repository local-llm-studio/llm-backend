"""An emoji for an AI and for a voice (shown instead of the name's first letter).

Revision ID: 0045
Revises: 0044
Create Date: 2026-11-01
"""

from alembic import op

revision = "0045"
down_revision = "0044"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE ai_profiles ADD COLUMN icon TEXT NOT NULL DEFAULT ''")
    op.execute("ALTER TABLE voices ADD COLUMN icon TEXT NOT NULL DEFAULT ''")


def downgrade() -> None:
    op.execute("ALTER TABLE voices DROP COLUMN icon")
    op.execute("ALTER TABLE ai_profiles DROP COLUMN icon")
