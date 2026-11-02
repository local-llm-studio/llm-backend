"""Notes in a project (its Notes tab).

Revision ID: 0048
Revises: 0047
Create Date: 2026-11-02
"""

from alembic import op

revision = "0048"
down_revision = "0047"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE TABLE project_notes ("
        "id TEXT PRIMARY KEY, project_id TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', "
        "body TEXT NOT NULL DEFAULT '', created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL)"
    )
    op.execute("CREATE INDEX ix_project_notes_project_id ON project_notes (project_id)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_project_notes_project_id")
    op.execute("DROP TABLE project_notes")
