"""Web search on by default (PHASE11.md item 83, changed 2026-10-17 at the user's request).

The model now decides per question whether to search (a question that needs no search sends
nothing), so every normal chat gets the switch on; it can still be turned off per chat. The old
default (off) was never a choice the user made, so existing chats are switched on too.

Revision ID: 0026
Revises: 0025
Create Date: 2026-10-17
"""

from alembic import op

revision = "0026"
down_revision = "0025"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("UPDATE chats SET use_web = 1 WHERE kind = 'chat'")


def downgrade() -> None:
    pass  # which chats had it off before cannot be known; the switch stays as it is
