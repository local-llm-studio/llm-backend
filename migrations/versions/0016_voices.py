"""Voice Studio (VoiceStudio_1.md V2-V3): voices that belong to a named person with recorded
consent, recording sessions (microphone and audio settings per sitting) and takes (one recorded
sentence each, with its quality checks and review status). Files live in DATA_DIR/voices/<id>/.

Revision ID: 0016
Revises: 0015
Create Date: 2026-10-10
"""

from alembic import op

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE voices (
            id TEXT PRIMARY KEY,
            folder_path TEXT NOT NULL,
            name TEXT NOT NULL,
            speaker_name TEXT NOT NULL,
            languages_json TEXT NOT NULL DEFAULT '[]',
            consent_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'draft',
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE TABLE voice_sessions (
            id TEXT PRIMARY KEY,
            voice_id TEXT NOT NULL REFERENCES voices(id) ON DELETE CASCADE,
            started_at DATETIME NOT NULL,
            device_label TEXT NOT NULL DEFAULT '',
            sample_rate INTEGER NOT NULL,
            channels INTEGER NOT NULL,
            requested_constraints_json TEXT NOT NULL DEFAULT '{}',
            applied_constraints_json TEXT NOT NULL DEFAULT '{}',
            room_note TEXT NOT NULL DEFAULT '',
            distance_note TEXT NOT NULL DEFAULT '',
            notes TEXT NOT NULL DEFAULT '',
            app_version TEXT NOT NULL DEFAULT ''
        )
        """
    )
    op.execute("CREATE INDEX ix_voice_sessions_voice_id ON voice_sessions (voice_id)")
    op.execute(
        """
        CREATE TABLE voice_takes (
            id TEXT PRIMARY KEY,
            voice_id TEXT NOT NULL REFERENCES voices(id) ON DELETE CASCADE,
            session_id TEXT REFERENCES voice_sessions(id) ON DELETE SET NULL,
            language TEXT NOT NULL,
            text TEXT NOT NULL,
            audio_path TEXT NOT NULL,
            duration_ms INTEGER NOT NULL,
            sample_rate INTEGER NOT NULL,
            quality_json TEXT NOT NULL DEFAULT '{}',
            review_status TEXT NOT NULL DEFAULT 'unreviewed',
            created_at DATETIME NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX ix_voice_takes_voice_id ON voice_takes (voice_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS voice_takes")
    op.execute("DROP TABLE IF EXISTS voice_sessions")
    op.execute("DROP TABLE IF EXISTS voices")
