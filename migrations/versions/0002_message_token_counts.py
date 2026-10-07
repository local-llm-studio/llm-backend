"""Store prompt and completion token counts per assistant message (for the context meter).

Plain ALTER TABLE ADD/DROP COLUMN (no batch mode): batch mode would rebuild the table and drop
the FTS triggers and CHECK constraints. DROP COLUMN needs SQLite 3.35+.

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-07
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN prompt_tokens INTEGER")
    op.execute("ALTER TABLE messages ADD COLUMN completion_tokens INTEGER")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN completion_tokens")
    op.execute("ALTER TABLE messages DROP COLUMN prompt_tokens")
