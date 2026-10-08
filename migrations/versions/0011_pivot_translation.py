"""Lao pivot translation (Phase 7 item 37).

- chats.pivot_lang: '' (off), 'en' or 'th'.
- messages.pivot_json: both texts of a translated turn. A user message keeps
  {"lang", "pivot"} (the question as sent to the model); a reply keeps {"lang", "original"}
  (the model's answer before it was translated back to Lao). `content` stays in Lao.
- eval_runs.pivot_lang: an evaluation run through the pivot, to compare with direct answers.

Revision ID: 0011
Revises: 0010
Create Date: 2026-10-08
"""

from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE chats ADD COLUMN pivot_lang TEXT NOT NULL DEFAULT '' CHECK (pivot_lang IN ('','en','th'))")
    op.execute("ALTER TABLE messages ADD COLUMN pivot_json TEXT")
    op.execute("ALTER TABLE eval_runs ADD COLUMN pivot_lang TEXT NOT NULL DEFAULT ''")


def downgrade() -> None:
    op.execute("ALTER TABLE eval_runs DROP COLUMN pivot_lang")
    op.execute("ALTER TABLE messages DROP COLUMN pivot_json")
    op.execute("ALTER TABLE chats DROP COLUMN pivot_lang")
