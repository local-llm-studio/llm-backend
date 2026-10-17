"""The details of a reply's error (e.g. what the picture program said), not only its code.

Revision ID: 0035
Revises: 0034
Create Date: 2026-10-17
"""

from alembic import op

revision = "0035"
down_revision = "0034"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN error_params_json TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN error_params_json")
