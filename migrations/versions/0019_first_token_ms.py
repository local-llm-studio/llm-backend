"""Time to the first token of a reply.

- messages.first_token_ms: from sending the request to the first piece the model sent (thinking
  or answer). It covers loading the model and reading the prompt, as measured by the app.

Revision ID: 0019
Revises: 0018
Create Date: 2026-10-15
"""

from alembic import op

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN first_token_ms INTEGER")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN first_token_ms")
