"""The example bank switch per AI (Phase 16 item 130): on by default.

Revision ID: 0039
Revises: 0038
Create Date: 2026-10-23
"""

from alembic import op

revision = "0039"
down_revision = "0038"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE ai_profiles ADD COLUMN example_bank BOOLEAN NOT NULL DEFAULT 1")


def downgrade() -> None:
    op.execute("ALTER TABLE ai_profiles DROP COLUMN example_bank")
