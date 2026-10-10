"""Voice Studio V5-V6: voice models (a reference clip for an engine, or later a fine-tuned model)
and listening evaluations (blind sessions that compare a voice model with the current voice).

Revision ID: 0017
Revises: 0016
Create Date: 2026-10-10
"""

from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE voice_models (
            id TEXT PRIMARY KEY,
            voice_id TEXT NOT NULL REFERENCES voices(id) ON DELETE CASCADE,
            engine TEXT NOT NULL,
            kind TEXT NOT NULL,
            artifact_path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            license_note TEXT NOT NULL DEFAULT '',
            measured_json TEXT NOT NULL DEFAULT '{}',
            created_at DATETIME NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX ix_voice_models_voice_id ON voice_models (voice_id)")
    op.execute(
        """
        CREATE TABLE voice_evals (
            id TEXT PRIMARY KEY,
            voice_id TEXT NOT NULL REFERENCES voices(id) ON DELETE CASCADE,
            model_id TEXT REFERENCES voice_models(id) ON DELETE SET NULL,
            session_id TEXT,
            rater TEXT NOT NULL DEFAULT '',
            scores_json TEXT NOT NULL DEFAULT '{}',
            created_at DATETIME NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX ix_voice_evals_voice_id ON voice_evals (voice_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS voice_evals")
    op.execute("DROP TABLE IF EXISTS voice_models")
