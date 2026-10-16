"""Projects (PHASE11.md item 86): a chat folder's instructions and chosen Knowledge documents.

instructions: added to the system prompt of the folder's chats. document_ids_json: the documents
its chats search when "Use my documents" is on (NULL: all documents).

Revision ID: 0025
Revises: 0024
Create Date: 2026-10-16
"""

from alembic import op

revision = "0025"
down_revision = "0024"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE chat_folders ADD COLUMN instructions TEXT NOT NULL DEFAULT ''")
    op.execute("ALTER TABLE chat_folders ADD COLUMN document_ids_json TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE chat_folders DROP COLUMN document_ids_json")
    op.execute("ALTER TABLE chat_folders DROP COLUMN instructions")
