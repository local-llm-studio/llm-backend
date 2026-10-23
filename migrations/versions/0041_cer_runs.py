"""CER tests of speech models on Voice Studio's accepted takes (Phase 17 item 137).

Revision ID: 0041
Revises: 0040
Create Date: 2026-10-23
"""

from alembic import op

revision = "0041"
down_revision = "0040"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE TABLE cer_runs ("
        " id TEXT PRIMARY KEY,"
        " voice_id TEXT NOT NULL REFERENCES voices(id) ON DELETE CASCADE,"
        " model TEXT NOT NULL,"
        " language TEXT NOT NULL DEFAULT '',"
        " status TEXT NOT NULL,"
        " takes INTEGER NOT NULL DEFAULT 0,"
        " cer REAL,"
        " seconds REAL,"
        " device TEXT,"
        " error TEXT,"
        " results_json TEXT NOT NULL DEFAULT '[]',"
        " created_at TIMESTAMP NOT NULL)"
    )
    op.execute("CREATE INDEX ix_cer_runs_voice_id ON cer_runs (voice_id)")


def downgrade() -> None:
    op.execute("DROP TABLE cer_runs")
