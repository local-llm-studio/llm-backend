"""Auto-titles and summaries of long chats.

- chats.title_auto: the title was made by the app (first words, then the model); a rename by
  the user sets it to 0 so the app never overwrites it.
- chats.summary_upto_id: the last message folded into chats.summary (the column exists since
  0001). The summary only applies while that message is on the chat's current path.

Plain ALTER TABLE (no batch mode), as in 0002/0003.

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-08
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE chats ADD COLUMN title_auto BOOLEAN NOT NULL DEFAULT 1")
    op.execute("ALTER TABLE chats ADD COLUMN summary_upto_id TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE chats DROP COLUMN summary_upto_id")
    op.execute("ALTER TABLE chats DROP COLUMN title_auto")
