"""Agent mode (Phase 6): per-chat switch and grants, voice flag on messages, audit details.

- chats.agent_mode: off by default; chats.agent_grants_json: "allow for this chat" choices.
- messages.input_source: 'voice' turns are treated more strictly (docs/AGENT_THREAT_MODEL.md T-2).
- tool_calls (exists since 0001): hash of the exact arguments, what the dialog showed, error,
  approval expiry, and whether untrusted content was already in the turn.

Plain ALTER TABLE, as in 0002-0005.

Revision ID: 0006
Revises: 0005
Create Date: 2026-10-08
"""

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

TOOL_CALL_COLUMNS = [
    ("args_hash", "TEXT"),
    ("preview_json", "TEXT"),
    ("error_json", "TEXT"),
    ("expires_at", "DATETIME"),
    ("tainted", "BOOLEAN NOT NULL DEFAULT 0"),
    ("source", "TEXT NOT NULL DEFAULT 'text' CHECK (source IN ('text','voice'))"),
]


def upgrade() -> None:
    op.execute("ALTER TABLE chats ADD COLUMN agent_mode BOOLEAN NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE chats ADD COLUMN agent_grants_json TEXT")
    op.execute(
        "ALTER TABLE messages ADD COLUMN input_source TEXT NOT NULL DEFAULT 'text' "
        "CHECK (input_source IN ('text','voice'))"
    )
    for name, spec in TOOL_CALL_COLUMNS:
        op.execute(f"ALTER TABLE tool_calls ADD COLUMN {name} {spec}")
    op.execute("CREATE INDEX ix_tool_calls_message_id ON tool_calls (message_id)")
    op.execute("CREATE INDEX ix_tool_calls_created_at ON tool_calls (created_at)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_tool_calls_created_at")
    op.execute("DROP INDEX IF EXISTS ix_tool_calls_message_id")
    for name, _ in reversed(TOOL_CALL_COLUMNS):
        op.execute(f"ALTER TABLE tool_calls DROP COLUMN {name}")
    op.execute("ALTER TABLE messages DROP COLUMN input_source")
    op.execute("ALTER TABLE chats DROP COLUMN agent_grants_json")
    op.execute("ALTER TABLE chats DROP COLUMN agent_mode")
