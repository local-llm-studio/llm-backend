"""Risks of a training run, checked before it starts (risk levels with plain
explanations; "start anyway" for warnings, never for failed checks).

The numbers that decide a level are heuristics, not measured truths: the record minimum and the
passes limit are settings with cautious defaults; MEMORIZED_LOSS and WARN_PASSES are constants.
Each risk is {"code", "level": "warn" | "high", "params"}; the frontend explains the code.
"""

import math
import re
from typing import Any

BATCH, GRAD_ACCUM = 1, 4  # what the app writes into every run's config (services/training.py)
VAL, TEST = 0.1, 0.1  # the split prepare.py makes
WARN_PASSES = 3.0  # more passes over the same data than this: a warning
# a final training loss below this: the model has most likely learned its data by heart
MEMORIZED_LOSS = 0.05
THINKING = re.compile(r"think|reason", re.IGNORECASE)


def split_estimate(records: int) -> dict[str, int]:
    """How prepare.py splits this many conversations (it groups by question, so the real split can
    differ a little when a question has several answers)."""
    n_test, n_val = round(records * TEST), round(records * VAL)
    if records >= 3:  # prepare keeps at least one in each non-empty split
        n_test, n_val = max(n_test, 1), max(n_val, 1)
    return {"train": max(records - n_test - n_val, 0), "val": n_val, "test": n_test}


def planned_steps(train: int, max_steps: int, epochs: float) -> int:
    if max_steps > 0:
        return max_steps
    return max(1, math.ceil(epochs * train / (BATCH * GRAD_ACCUM))) if train else 0


def passes(train: int, steps: int) -> float | None:
    """How many times each training conversation is seen (steps x examples per step / records)."""
    return round(steps * BATCH * GRAD_ACCUM / train, 1) if train else None


def assess(
    records: int,
    *,
    max_steps: int,
    epochs: float,
    base_model: str,
    min_records: int,
    max_passes: float,
    from_run_loss: float | None = None,
) -> dict[str, Any]:
    split = split_estimate(records)
    steps = planned_steps(split["train"], max_steps, epochs)
    seen = passes(split["train"], steps)
    risks: list[dict[str, Any]] = []
    if records < min_records:
        risks.append({"code": "FEW_RECORDS", "level": "high", "params": {"records": records, "min": min_records}})
    if seen is not None and seen > WARN_PASSES:
        level = "high" if seen > max_passes else "warn"
        risks.append({"code": "MANY_PASSES", "level": level, "params": {"passes": seen, "steps": steps}})
    if split["val"] == 0:
        # never "start anyway" (routers/training.py): without validation nothing shows memorizing
        risks.append({"code": "NO_VALIDATION", "level": "high", "params": {"records": records}})
    if THINKING.search(base_model):
        risks.append({"code": "THINKING_BASE", "level": "warn", "params": {"base": base_model}})
    if from_run_loss is not None and from_run_loss < MEMORIZED_LOSS:
        risks.append({"code": "FROM_MEMORIZED", "level": "high", "params": {"loss": round(from_run_loss, 4)}})
    return {"records": records, **split, "steps": steps, "passes": seen, "risks": risks}
