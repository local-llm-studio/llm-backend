"""Follow-up questions under an answer (PHASE12.md item 93): messages.followups_json.

Revision ID: 0027
Revises: 0026
Create Date: 2026-10-17
"""

from alembic import op

revision = "0027"
down_revision = "0026"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN followups_json TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN followups_json")
