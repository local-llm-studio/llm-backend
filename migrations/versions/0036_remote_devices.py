"""Phones paired over home Wi-Fi (Phase 14 item 115, threat model T-21): only the device key's hash.

Revision ID: 0036
Revises: 0035
Create Date: 2026-10-19
"""

from alembic import op

revision = "0036"
down_revision = "0035"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE TABLE remote_devices ("
        " id TEXT PRIMARY KEY,"
        " name TEXT NOT NULL,"
        " key_hash TEXT NOT NULL UNIQUE,"
        " created_at TIMESTAMP NOT NULL,"
        " last_seen TIMESTAMP)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE remote_devices")
