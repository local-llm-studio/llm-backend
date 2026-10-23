"""Blind human rating sessions and their A/B votes (Phase 16 item 132).

Revision ID: 0040
Revises: 0039
Create Date: 2026-10-23
"""

from alembic import op

revision = "0040"
down_revision = "0039"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE TABLE blind_sessions ("
        " id TEXT PRIMARY KEY,"
        " run_id TEXT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,"
        " rater TEXT NOT NULL,"
        " seed INTEGER NOT NULL,"
        " created_at TIMESTAMP NOT NULL,"
        " finished_at TIMESTAMP)"
    )
    op.execute("CREATE INDEX ix_blind_sessions_run_id ON blind_sessions (run_id)")
    op.execute(
        "CREATE TABLE blind_votes ("
        " id TEXT PRIMARY KEY,"
        " session_id TEXT NOT NULL REFERENCES blind_sessions(id) ON DELETE CASCADE,"
        " pair_key TEXT NOT NULL,"
        " model_a TEXT NOT NULL,"
        " model_b TEXT NOT NULL,"
        " choice TEXT NOT NULL,"
        " created_at TIMESTAMP NOT NULL)"
    )
    op.execute("CREATE INDEX ix_blind_votes_session_id ON blind_votes (session_id)")


def downgrade() -> None:
    op.execute("DROP TABLE blind_votes")
    op.execute("DROP TABLE blind_sessions")
