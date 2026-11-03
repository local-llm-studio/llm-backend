"""A task can belong to a project: it works in the project's folder (T-20c).

Revision ID: 0052
Revises: 0051
Create Date: 2026-11-03
"""

from alembic import op

revision = "0052"
down_revision = "0051"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE agent_tasks ADD COLUMN project_id TEXT")
    op.execute("CREATE INDEX ix_agent_tasks_project_id ON agent_tasks (project_id)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_agent_tasks_project_id")
    op.execute("ALTER TABLE agent_tasks DROP COLUMN project_id")
