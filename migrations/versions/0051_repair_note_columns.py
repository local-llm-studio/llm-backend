"""Add the columns 0049 gained after it first ran: a database that ran the first 0049 (the project's
role only) lacks chats.use_notes and project_notes.icon. Each is added only when missing.

Revision ID: 0051
Revises: 0050
Create Date: 2026-11-02
"""

import sqlalchemy as sa
from alembic import op

revision = "0051"
down_revision = "0050"
branch_labels = None
depends_on = None

MISSING = [
    ("chats", "use_notes", "BOOLEAN NOT NULL DEFAULT 1"),
    ("project_notes", "icon", "TEXT NOT NULL DEFAULT ''"),
]


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    for table, column, kind in MISSING:
        if column not in {c["name"] for c in inspector.get_columns(table)}:
            op.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")


def downgrade() -> None:
    pass  # 0049's downgrade removes them
