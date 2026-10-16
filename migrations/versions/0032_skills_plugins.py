"""Skills and plugins (PHASE13.md items 101-102; threat model T-19).

A skill is text (instructions) the chat's model may follow; a plugin is a bundle of skills and
saved prompts. Nothing in either runs.

Revision ID: 0032
Revises: 0031
Create Date: 2026-10-17
"""

from alembic import op

revision = "0032"
down_revision = "0031"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE plugins (
            id TEXT PRIMARY KEY,
            slug TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            version TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL CHECK (source IN ('catalog','import')),
            requires_json TEXT NOT NULL DEFAULT '[]',
            enabled BOOLEAN NOT NULL DEFAULT 1,
            created_at TIMESTAMP NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE TABLE skills (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL,
            body TEXT NOT NULL,
            enabled BOOLEAN NOT NULL DEFAULT 1,
            source TEXT NOT NULL CHECK (source IN ('catalog','user','import','plugin')),
            plugin_id TEXT REFERENCES plugins(id) ON DELETE CASCADE,
            created_at TIMESTAMP NOT NULL,
            updated_at TIMESTAMP NOT NULL
        )
        """
    )
    op.execute("ALTER TABLE prompts ADD COLUMN plugin_id TEXT REFERENCES plugins(id) ON DELETE CASCADE")
    op.execute("ALTER TABLE messages ADD COLUMN skills_json TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN skills_json")
    with op.batch_alter_table("prompts") as b:
        b.drop_column("plugin_id")
    op.execute("DROP TABLE skills")
    op.execute("DROP TABLE plugins")
