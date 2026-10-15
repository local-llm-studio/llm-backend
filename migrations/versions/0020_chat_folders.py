"""Chat folders (chat list).

- chat_folders(id, name, created_at)
- chats.folder_id: the folder a chat is in, or NULL. No foreign key (plain ALTER TABLE); deleting a
  folder sets its chats' folder_id to NULL in code, so the chats stay.

Revision ID: 0020
Revises: 0019
Create Date: 2026-10-15
"""

from alembic import op

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE chat_folders (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 80),
            created_at TIMESTAMP NOT NULL
        )
        """
    )
    op.execute("ALTER TABLE chats ADD COLUMN folder_id TEXT")
    op.execute("CREATE INDEX ix_chats_folder_id ON chats (folder_id)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_chats_folder_id")
    op.execute("ALTER TABLE chats DROP COLUMN folder_id")
    op.execute("DROP TABLE chat_folders")
