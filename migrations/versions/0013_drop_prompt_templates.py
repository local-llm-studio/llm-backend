"""Remove the prompt library (system prompt templates): no longer used. "My AI" is rebuilt on its
own tables later (PHASE9.md).

Revision ID: 0013
Revises: 0012
Create Date: 2026-10-08
"""

from alembic import op

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP TABLE IF EXISTS prompt_templates")
    # a remembered page that no longer exists
    op.execute("DELETE FROM settings WHERE key = 'ui.page.studio' AND value_json = '\"templates\"'")


def downgrade() -> None:
    # The table comes back empty (0007 + 0012 columns); the templates themselves are gone.
    op.execute(
        """
        CREATE TABLE prompt_templates (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            system_prompt TEXT NOT NULL DEFAULT '',
            provider TEXT,
            model TEXT,
            params_json TEXT NOT NULL DEFAULT '{}',
            tags TEXT NOT NULL DEFAULT '[]',
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            use_knowledge BOOLEAN NOT NULL DEFAULT 0,
            use_memory BOOLEAN NOT NULL DEFAULT 1,
            agent_mode BOOLEAN NOT NULL DEFAULT 0,
            pivot_lang TEXT NOT NULL DEFAULT '',
            purpose TEXT NOT NULL DEFAULT ''
        )
        """
    )
