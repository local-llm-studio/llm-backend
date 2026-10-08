"""My AI (the prompt library grows into assistants): a template also remembers whether its
chats use the user's documents, long-term memory, Agent mode and the Lao pivot translation.

Revision ID: 0012
Revises: 0011
Create Date: 2026-10-08
"""

from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None

COLUMNS = [
    ("use_knowledge", "BOOLEAN NOT NULL DEFAULT 0"),
    ("use_memory", "BOOLEAN NOT NULL DEFAULT 1"),
    ("agent_mode", "BOOLEAN NOT NULL DEFAULT 0"),
    ("pivot_lang", "TEXT NOT NULL DEFAULT ''"),
    ("purpose", "TEXT NOT NULL DEFAULT ''"),
]


def upgrade() -> None:
    for name, spec in COLUMNS:
        op.execute(f"ALTER TABLE prompt_templates ADD COLUMN {name} {spec}")


def downgrade() -> None:
    for name, _ in reversed(COLUMNS):
        op.execute(f"ALTER TABLE prompt_templates DROP COLUMN {name}")
