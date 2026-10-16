"""Agent readiness test runs (Phase 10 item 70).

- agent_bench_runs: one model's run through the fixed tasks (app/agent/bench_tasks.py): status,
  passed / total, and each task's result (passed, why, steps, seconds, the answer's start).

Revision ID: 0022
Revises: 0021
Create Date: 2026-10-16
"""

from alembic import op

revision = "0022"
down_revision = "0021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE agent_bench_runs (
            id TEXT PRIMARY KEY,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'running'
                CHECK (status IN ('running','finished','cancelled','failed','interrupted')),
            passed INTEGER NOT NULL DEFAULT 0,
            total INTEGER NOT NULL DEFAULT 0,
            results_json TEXT NOT NULL DEFAULT '[]',
            error_json TEXT,
            started_at TIMESTAMP NOT NULL,
            finished_at TIMESTAMP
        )
        """
    )
    op.execute("CREATE INDEX ix_agent_bench_runs_model ON agent_bench_runs (provider, model)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_agent_bench_runs_model")
    op.execute("DROP TABLE agent_bench_runs")
