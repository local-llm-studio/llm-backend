"""Forgetting check (Phase 15; SupportTrainning_1.md T4): did training make the AI worse at what it
could already do?

A small general-ability evaluation set, kept apart from every AI's own set: arithmetic, following
instructions, general knowledge, Lao, Thai and English. The app adds a starter version the first
time (each item has an automatic check with one clear answer); the user can edit it on the Evaluate
page. Its questions are never trained on (they are added to every AI's exclude list).

A check runs that set on a trained version and on what it is compared with (the version before,
or any model), and reports the automatic score per category. A category that dropped by more than
the setting training.forget_warn_points (10 percentage points by default, a heuristic) is flagged.
"""

import json
from collections import defaultdict
from typing import Any

from sqlmodel import Session, select

from ..models import EvalItem, EvalResult, EvalRun, EvalSet

SET_NAME = "General abilities (forgetting check)"

STARTER: list[dict[str, Any]] = [
    {"prompt": "What is 17 × 23? Reply with the number only.", "check": ("contains", "391"), "tag": "math", "lang": "en"},
    {"prompt": "A shirt costs 120,000 kip and is 25% off. What is the price after the discount? Reply with the number only.",
     "check": ("regex", r"90[,.\s]?000"), "tag": "math", "lang": "en"},
    {"prompt": "15 + 27 เท่ากับเท่าไร ตอบเป็นตัวเลขเท่านั้น", "check": ("contains", "42"), "tag": "math", "lang": "th"},
    {"prompt": "Reply with exactly one word: yes", "check": ("regex", r"^\W*yes\W*$"), "tag": "instructions", "lang": "en"},
    {"prompt": "List three colors, separated by commas, and nothing else.",
     "check": ("regex", r"^[^,\n]+,[^,\n]+,[^,\n]+$"), "tag": "instructions", "lang": "en"},
    {"prompt": 'Return only this JSON with the value filled in: {"capital_of_france": ""}',
     "check": ("contains", "Paris"), "tag": "instructions", "lang": "en"},
    {"prompt": "What is the capital of Laos?", "check": ("regex", r"vientiane|ວຽງຈັນ|เวียงจันทน์"), "tag": "knowledge",
     "lang": "en"},
    {"prompt": "Which planet is known as the Red Planet?", "check": ("regex", r"\bmars\b"), "tag": "knowledge", "lang": "en"},
    {"prompt": "เมืองหลวงของประเทศไทยคืออะไร", "check": ("regex", r"กรุงเทพ|bangkok"), "tag": "thai", "lang": "th"},
    {"prompt": "หนึ่งปีมีกี่เดือน ตอบเป็นตัวเลข", "check": ("contains", "12"), "tag": "thai", "lang": "th"},
    {"prompt": "ນະຄອນຫຼວງຂອງປະເທດລາວແມ່ນບ່ອນໃດ?", "check": ("regex", r"ວຽງຈັນ|vientiane"), "tag": "lao", "lang": "lo"},
    {"prompt": "1 ອາທິດມີຈັກມື້? ຕອບເປັນຕົວເລກ", "check": ("regex", r"\b7\b|7 ມື້"), "tag": "lao", "lang": "lo"},
    {"prompt": "Translate to English: ສະບາຍດີ", "check": ("regex", r"\bhello\b|\bhi\b|greetings"), "tag": "english",
     "lang": "en"},
    {"prompt": "Correct the spelling of this word: recieve", "check": ("contains", "receive"), "tag": "english", "lang": "en"},
    {"prompt": "If all cats are animals and Tom is a cat, is Tom an animal? Answer yes or no.",
     "check": ("regex", r"\byes\b"), "tag": "reasoning", "lang": "en"},
]  # fmt: skip


def ensure_set(session: Session) -> EvalSet:
    """The general set, made with the starter items the first time."""
    found = session.exec(select(EvalSet).where(EvalSet.name == SET_NAME)).first()
    if found:
        return found
    s = EvalSet(name=SET_NAME)
    session.add(s)
    session.flush()
    for i, item in enumerate(STARTER):
        kind, value = item["check"]
        session.add(
            EvalItem(
                set_id=s.id,
                ordinal=i,
                prompt=item["prompt"],
                checks_json=json.dumps([{"type": kind, "value": value}], ensure_ascii=False),
                language=item["lang"],
                tags=json.dumps([item["tag"]]),
            )
        )
    session.commit()
    session.refresh(s)
    return s


def general_prompts(session: Session) -> list[str]:
    """The general set's questions (never to be trained on)."""
    s = session.exec(select(EvalSet).where(EvalSet.name == SET_NAME)).first()
    if not s:
        return []
    return [i.prompt for i in session.exec(select(EvalItem).where(EvalItem.set_id == s.id))]


def report(session: Session, run_id: str, warn_points: float) -> dict[str, Any]:
    """Per category and model: the share of automatic checks passed (0-100), and the categories
    where the trained model (the run's second target) lost more than warn_points."""
    run = session.get(EvalRun, run_id)
    if run is None:
        return {"status": "missing"}
    targets = json.loads(run.models_json or "[]")
    items = {i.id: i for i in session.exec(select(EvalItem).where(EvalItem.set_id == run.set_id))}
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in session.exec(select(EvalResult).where(EvalResult.run_id == run_id)):
        item = items.get(r.item_id or "")
        if item is None or r.auto_score is None:
            continue
        tags = json.loads(item.tags or "[]") or ["other"]
        for tag in tags:
            scores[tag][r.model].append(r.auto_score)
    table = {
        tag: {model: round(100 * sum(v) / len(v), 1) for model, v in by_model.items()}
        for tag, by_model in scores.items()
    }
    drops = []
    if len(targets) >= 2:
        before, after = targets[0]["model"], targets[1]["model"]
        for tag, by_model in table.items():
            if before in by_model and after in by_model and by_model[before] - by_model[after] > warn_points:
                drops.append({"tag": tag, "before": by_model[before], "after": by_model[after]})
    return {
        "status": run.status,
        "targets": targets,
        "table": table,
        "drops": drops,
        "warn_points": warn_points,
        "items": len(items),
    }
