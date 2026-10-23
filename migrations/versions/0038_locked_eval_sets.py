"""Locked evaluation sets and the set's hash on every evaluation run (Phase 16 item 129, T2).

Revision ID: 0038
Revises: 0037
Create Date: 2026-10-23
"""

from alembic import op

revision = "0038"
down_revision = "0037"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE eval_sets ADD COLUMN locked BOOLEAN NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE eval_sets ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
    op.execute("ALTER TABLE eval_sets ADD COLUMN parent_id TEXT")
    op.execute("ALTER TABLE eval_runs ADD COLUMN set_hash TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE eval_runs DROP COLUMN set_hash")
    op.execute("ALTER TABLE eval_sets DROP COLUMN parent_id")
    op.execute("ALTER TABLE eval_sets DROP COLUMN version")
    op.execute("ALTER TABLE eval_sets DROP COLUMN locked")
