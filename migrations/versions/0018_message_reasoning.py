"""The model's thinking (reasoning) before its answer.

- messages.reasoning: the reasoning text the provider sent (Ollama `message.thinking`, LM Studio
  `reasoning_content`). Shown folded above the answer; never sent back to the model, not
  searched, not shared and not in training exports.
- messages.reasoning_ms: time from the first to the last reasoning piece, as measured.

Revision ID: 0018
Revises: 0017
Create Date: 2026-10-15
"""

from alembic import op

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN reasoning TEXT")
    op.execute("ALTER TABLE messages ADD COLUMN reasoning_ms INTEGER")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN reasoning_ms")
    op.execute("ALTER TABLE messages DROP COLUMN reasoning")
