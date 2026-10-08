"""Evaluation suite (Phase 7 item 34).

Sets of prompts (with optional reference answers, automatic checks, language and tags) are run
against chosen models one at a time; every output is stored with latency and tokens/sec. The
user's manual rating is the main score; automatic checks and an optional LLM judge are hints.

Revision ID: 0010
Revises: 0009
Create Date: 2026-10-08
"""

from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE TABLE eval_sets (id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at DATETIME NOT NULL)")
    op.execute(
        """
        CREATE TABLE eval_items (
            id TEXT PRIMARY KEY,
            set_id TEXT NOT NULL REFERENCES eval_sets(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL DEFAULT 0,
            prompt TEXT NOT NULL,
            reference TEXT NOT NULL DEFAULT '',
            checks_json TEXT NOT NULL DEFAULT '[]',
            language TEXT NOT NULL DEFAULT '',
            tags TEXT NOT NULL DEFAULT '[]'
        )
        """
    )
    op.execute("CREATE INDEX ix_eval_items_set_id ON eval_items (set_id)")
    op.execute(
        """
        CREATE TABLE eval_runs (
            id TEXT PRIMARY KEY,
            set_id TEXT NOT NULL REFERENCES eval_sets(id) ON DELETE CASCADE,
            models_json TEXT NOT NULL DEFAULT '[]',
            judge_json TEXT,
            status TEXT NOT NULL DEFAULT 'running'
                CHECK (status IN ('running','done','cancelled','error','interrupted')),
            error_json TEXT,
            started_at DATETIME NOT NULL,
            finished_at DATETIME
        )
        """
    )
    op.execute("CREATE INDEX ix_eval_runs_set_id ON eval_runs (set_id)")
    op.execute(
        """
        CREATE TABLE eval_results (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
            item_id TEXT REFERENCES eval_items(id) ON DELETE SET NULL,
            model TEXT NOT NULL,
            provider TEXT NOT NULL DEFAULT '',
            prompt TEXT NOT NULL DEFAULT '',
            output TEXT NOT NULL DEFAULT '',
            error_code TEXT,
            latency_ms INTEGER,
            tokens_per_sec REAL,
            auto_score REAL,
            checks_json TEXT,
            manual_rating TEXT CHECK (manual_rating IN ('good','ok','bad')),
            judge_score REAL,
            notes TEXT NOT NULL DEFAULT ''
        )
        """
    )
    op.execute("CREATE INDEX ix_eval_results_run_id ON eval_results (run_id)")


def downgrade() -> None:
    for t in ("eval_results", "eval_runs", "eval_items", "eval_sets"):
        op.execute(f"DROP TABLE IF EXISTS {t}")
