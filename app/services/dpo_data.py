"""Preference pairs for DPO (Phase 15) from the Review page: a question, the answer the user wrote
as right ("chosen") and the model's original answer ("rejected"). Enabled corrections only, with
the same best-effort redaction as the dataset export, and never a question from the AI's
evaluation set. Written to <AI folder>/datasets/dpo.jsonl (and dpo_val.jsonl, a tenth of the pairs
when there are enough, with a fixed seed), replaced each time so nothing is counted twice.
"""

import json
import random
from pathlib import Path

from sqlmodel import Session, col, select

from ..models import Correction
from .redact import redact
from .teacher_data import norm, questions_in

MIN_FOR_VALIDATION = 20
SEED = 3407


def pairs(session: Session, exclude: Path | None) -> list[dict]:
    """The usable pairs: both answers present and different, the question not in the eval set."""
    banned = questions_in([exclude]) if exclude else set()
    out = []
    rows = session.exec(
        select(Correction).where(Correction.enabled == True).order_by(col(Correction.created_at))  # noqa: E712
    )
    for c in rows:
        chosen, rejected = c.corrected_answer.strip(), c.original_answer.strip()
        if not c.question.strip() or not chosen or not rejected or norm(chosen) == norm(rejected):
            continue
        if norm(c.question) in banned:
            continue
        out.append({
            "prompt": [{"role": "user", "content": redact(c.question)}],
            "chosen": [{"role": "assistant", "content": redact(chosen)}],
            "rejected": [{"role": "assistant", "content": redact(rejected)}],
        })  # fmt: skip
    return out


def write(folder: Path, rows: list[dict]) -> dict[str, int]:
    """Split and write the pairs; returns the counts."""
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    n_val = len(rows) // 10 if len(rows) >= MIN_FOR_VALIDATION else 0
    val, train = rows[:n_val], rows[n_val:]
    out = folder / "datasets"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("dpo.jsonl", train), ("dpo_val.jsonl", val)):
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    return {"train": len(train), "val": len(val)}
