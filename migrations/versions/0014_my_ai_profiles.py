"""My AI: the user's own models to train (PHASE9.md). A profile says how the model is made
(from scratch, fine-tuned from a downloaded model, or taught by another AI), and every saved
change becomes an immutable version. A chat remembers the AI and the version it uses.

Revision ID: 0014
Revises: 0013
Create Date: 2026-10-08
"""

from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE ai_profiles (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            slug TEXT NOT NULL UNIQUE,
            method TEXT NOT NULL,
            base_provider TEXT,
            base_model TEXT,
            teacher_provider TEXT,
            teacher_model TEXT,
            system_prompt TEXT NOT NULL DEFAULT '',
            params_json TEXT NOT NULL DEFAULT '{}',
            use_knowledge BOOLEAN NOT NULL DEFAULT 0,
            use_memory BOOLEAN NOT NULL DEFAULT 1,
            agent_mode BOOLEAN NOT NULL DEFAULT 0,
            pivot_lang TEXT NOT NULL DEFAULT '',
            license_note TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'draft',
            folder TEXT NOT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE TABLE ai_versions (
            id TEXT PRIMARY KEY,
            ai_id TEXT NOT NULL REFERENCES ai_profiles(id) ON DELETE CASCADE,
            version INTEGER NOT NULL,
            kind TEXT NOT NULL DEFAULT 'config',
            config_json TEXT NOT NULL,
            artifact_path TEXT,
            sha256 TEXT,
            notes TEXT NOT NULL DEFAULT '',
            created_at DATETIME NOT NULL,
            UNIQUE (ai_id, version)
        )
        """
    )
    op.execute("ALTER TABLE chats ADD COLUMN ai_id TEXT")
    # no FK on these two: plain columns can be dropped again; deleting an AI clears them
    op.execute("ALTER TABLE chats ADD COLUMN ai_version_id TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE chats DROP COLUMN ai_version_id")
    op.execute("ALTER TABLE chats DROP COLUMN ai_id")
    op.execute("DROP TABLE IF EXISTS ai_versions")
    op.execute("DROP TABLE IF EXISTS ai_profiles")
