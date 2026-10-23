"""Documents of one project (a project's folder): not on the Documents page, not searched by
other chats, deleted with the project.

Revision ID: 0042
Revises: 0041
Create Date: 2026-10-24
"""

from alembic import op

revision = "0042"
down_revision = "0041"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE documents ADD COLUMN project_id TEXT REFERENCES chat_folders(id) ON DELETE SET NULL")


def downgrade() -> None:
    op.execute("ALTER TABLE documents DROP COLUMN project_id")
