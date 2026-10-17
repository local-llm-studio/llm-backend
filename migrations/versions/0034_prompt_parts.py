"""What each prompt was made of, and the model load time (PHASE13.md items 105-107).

Revision ID: 0034
Revises: 0033
Create Date: 2026-10-17
"""

from alembic import op

revision = "0034"
down_revision = "0033"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN prompt_parts_json TEXT")
    op.execute("ALTER TABLE messages ADD COLUMN load_ms INTEGER")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN load_ms")
    op.execute("ALTER TABLE messages DROP COLUMN prompt_parts_json")
