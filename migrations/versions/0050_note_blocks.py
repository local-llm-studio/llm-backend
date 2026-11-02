"""A note's blocks (the Notion-like editor), kept beside its Markdown.

Revision ID: 0050
Revises: 0049
Create Date: 2026-11-02
"""

from alembic import op

revision = "0050"
down_revision = "0049"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE project_notes ADD COLUMN doc_json TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE project_notes DROP COLUMN doc_json")
