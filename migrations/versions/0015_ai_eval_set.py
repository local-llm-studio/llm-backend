"""My AI: the evaluation set that belongs to an AI. Its items are kept out of that AI's training
data and are used to compare its versions.

Revision ID: 0015
Revises: 0014
Create Date: 2026-10-09
"""

from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE ai_profiles ADD COLUMN eval_set_id TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE ai_profiles DROP COLUMN eval_set_id")
