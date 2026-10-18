"""Videos made on the Video page (Phase 14 item 118).

Revision ID: 0037
Revises: 0036
Create Date: 2026-10-19
"""

from alembic import op

revision = "0037"
down_revision = "0036"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE TABLE videos ("
        " id TEXT PRIMARY KEY,"
        " prompt TEXT NOT NULL,"
        " model_prompt TEXT,"
        " image_path TEXT,"
        " width INTEGER NOT NULL,"
        " height INTEGER NOT NULL,"
        " frames INTEGER NOT NULL,"
        " steps INTEGER NOT NULL,"
        " seed INTEGER NOT NULL,"
        " status TEXT NOT NULL,"
        " step INTEGER NOT NULL DEFAULT 0,"
        " error_code TEXT,"
        " error_detail TEXT,"
        " path TEXT,"
        " duration_ms INTEGER,"
        " created_at TIMESTAMP NOT NULL)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE videos")
