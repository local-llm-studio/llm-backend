"""Blind human rating (Phase 16 item 132, SupportTrainning_1.md T3): pairwise A/B votes.

A rating session takes one finished evaluation run with two or more models. Each question gives
one pair per two models that both answered it; the pairs' order and which answer is A come from the
session's stored seed, so a session shows the same pairs the same way when it is opened again. The
rater sees only the question and the two answers, never which model wrote them, and picks A, B or
a tie. Model names, win rates and agreement are shown only for finished sessions.

The numbers are simple counts (wins, ties, losses; win rate = wins + half the ties over votes),
the way side-by-side human preference is usually reported for a small team. With few votes they
say little, which the page says next to them.
"""

import csv
import io
import random
from itertools import combinations
from typing import Any

from ..models import BlindSession, BlindVote, EvalResult

CHOICES = ("a", "b", "tie")
FEW_VOTES = 30  # below this the page says the result is only a hint


def label(r: EvalResult) -> str:
    return f"{r.provider}:{r.model}" if r.provider else r.model


def pairs(results: list[EvalResult], seed: int) -> list[dict[str, Any]]:
    """Every pair of answers to the same question by two models, shuffled, with its sides set."""
    by_question: dict[str, list[EvalResult]] = {}
    for r in sorted(results, key=lambda r: r.id):
        if r.error_code or not r.output.strip():
            continue
        by_question.setdefault(r.item_id or r.prompt, []).append(r)
    out = []
    for group in by_question.values():
        one_each: dict[str, EvalResult] = {}
        for r in group:
            one_each.setdefault(label(r), r)
        for x, y in combinations(sorted(one_each.values(), key=lambda r: label(r)), 2):
            out.append((x, y))
    rnd = random.Random(seed)
    rnd.shuffle(out)
    shown = []
    for x, y in out:
        a, b = (y, x) if rnd.random() < 0.5 else (x, y)
        shown.append({"key": "|".join(sorted((x.id, y.id))), "a": a, "b": b})
    return shown


def winner(vote: BlindVote) -> str | None:
    """The winning model's label, or None for a tie."""
    if vote.choice == "tie":
        return None
    return vote.model_a if vote.choice == "a" else vote.model_b


def summary(sessions: list[BlindSession], votes: list[BlindVote]) -> dict[str, Any]:
    """Win rates per model and the raters' agreement, over finished sessions only."""
    done = {s.id: s for s in sessions if s.finished_at is not None}
    counted = [v for v in votes if v.session_id in done]
    models: dict[str, dict[str, Any]] = {}
    for v in counted:
        for m in (v.model_a, v.model_b):
            models.setdefault(m, {"model": m, "wins": 0, "ties": 0, "losses": 0, "votes": 0})
        w = winner(v)
        for m in (v.model_a, v.model_b):
            row = models[m]
            row["votes"] += 1
            if w is None:
                row["ties"] += 1
            elif w == m:
                row["wins"] += 1
            else:
                row["losses"] += 1
    for row in models.values():
        row["win_rate"] = round(100 * (row["wins"] + row["ties"] / 2) / row["votes"], 1) if row["votes"] else None
    # agreement: for each pair rated in two or more sessions, how often two raters chose the same
    by_pair: dict[str, list[str | None]] = {}
    for v in counted:
        by_pair.setdefault(v.pair_key, []).append(winner(v) or "tie")
    same = total = 0
    for choices in by_pair.values():
        for x, y in combinations(choices, 2):
            total += 1
            same += x == y
    return {
        "sessions": len(done),
        "votes": len(counted),
        "few_votes": FEW_VOTES,
        "models": sorted(models.values(), key=lambda r: -(r["win_rate"] or 0)),
        "agreement": {"pairs": total, "percent": round(100 * same / total, 1)} if total else None,
    }


def export_csv(sessions: list[BlindSession], votes: list[BlindVote], prompts: dict[str, str]) -> str:
    raters = {s.id: s.rater for s in sessions if s.finished_at is not None}
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["rater", "question", "model_a", "model_b", "choice", "winner", "voted_at"])
    for v in votes:
        if v.session_id in raters:
            w.writerow([raters[v.session_id], prompts.get(v.pair_key, ""), v.model_a, v.model_b, v.choice,
                        winner(v) or "tie", v.created_at.isoformat()])  # fmt: skip
    return out.getvalue()
