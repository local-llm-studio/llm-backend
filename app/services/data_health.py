"""A look at an AI's training data as a whole, before training: how much there is, the language
of the answers, how long the answers are, questions that are almost the same, answers too short
to teach anything, and the files it comes from. Counted from the source files as they are now."""

import json
from pathlib import Path
from typing import Any

from training.prepare import NEAR_DUPLICATE, _trigrams

from .dataset_import import language, norm_question
from .myai import NL, SOURCE_DIR

MAX_ROWS = 5_000  # rows looked at (the near-duplicate check compares every pair)
NEAR_MAX_ROWS = 2_000
SHORT_ANSWER = 5  # characters: an answer this short teaches little
LENGTHS = [(50, "≤50"), (200, "51–200"), (500, "201–500"), (2000, "501–2000"), (None, ">2000")]
MIN_ROWS = 100  # a rule of thumb: fewer rows than this rarely teach a language


def _rows(folder: Path) -> list[dict[str, Any]]:
    out = []
    for path in sorted((folder / SOURCE_DIR).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                messages = json.loads(line).get("messages") or []
            except (ValueError, AttributeError):
                continue
            users = [m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user"]
            last = messages[-1] if messages and isinstance(messages[-1], dict) else {}
            if users and last.get("role") == "assistant" and isinstance(last.get("content"), str):
                out.append({"file": path.name, "question": str(users[-1]), "answer": last["content"]})
            if len(out) >= MAX_ROWS:
                return out
    return out


def _key(line: str) -> tuple | None:
    """A conversation as it is compared for exact repeats (spacing and case aside), or None."""
    try:
        messages = json.loads(line).get("messages") or []
    except (ValueError, AttributeError):
        return None
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return None
    return tuple((m.get("role"), norm_question(str(m.get("content", "")))) for m in messages) or None


def duplicates(folder: Path) -> int:
    seen: set[tuple] = set()
    count = 0
    for path in sorted((folder / SOURCE_DIR).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key = _key(line)
            if key is None:
                continue
            count += key in seen
            seen.add(key)
    return count


def dedupe(folder: Path) -> int:
    """Remove conversations that are exactly the same as one before them (files by name, lines in
    order; spacing and case aside). The first one is kept. Returns how many were removed."""
    seen: set[tuple] = set()
    removed = 0
    for path in sorted((folder / SOURCE_DIR).glob("*.jsonl")):
        lines = path.read_text(encoding="utf-8-sig").split(NL)
        kept = []
        for line in lines:
            key = _key(line) if line.strip() else None
            if key is not None and key in seen:
                removed += 1
                continue
            if key is not None:
                seen.add(key)
            kept.append(line)
        if len(kept) != len(lines):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(NL.join(kept), encoding="utf-8", newline=NL)
            tmp.replace(path)
    return removed


def health(folder: Path) -> dict[str, Any]:
    rows = _rows(folder)
    languages = {"lo": 0, "th": 0, "en": 0, "other": 0}
    for r in rows:
        languages[language(r["answer"])] += 1
    lengths = {label: 0 for _, label in LENGTHS}
    for r in rows:
        n = len(r["answer"])
        lengths[next(label for limit, label in LENGTHS if limit is None or n <= limit)] += 1
    files: dict[str, int] = {}
    for r in rows:
        files[r["file"]] = files.get(r["file"], 0) + 1
    # the same question asked twice (spacing and case aside), and questions almost the same
    seen: dict[str, int] = {}
    for r in rows:
        key = norm_question(r["question"])
        seen[key] = seen.get(key, 0) + 1
    repeated = sum(n - 1 for n in seen.values() if n > 1)
    near = []
    checked = len(rows) <= NEAR_MAX_ROWS
    if checked:
        grams = [(_trigrams(r["question"]), r["question"]) for r in rows]
        for i, (gi, qi) in enumerate(grams):
            for gj, qj in grams[i + 1 :]:
                if gi and gj and qi != qj and 2 * len(gi & gj) / (len(gi) + len(gj)) >= NEAR_DUPLICATE:
                    near.append({"a": qi[:120], "b": qj[:120]})
                    break
    short = [r["question"][:120] for r in rows if len(r["answer"].strip()) < SHORT_ANSWER]
    tips = []
    if len(rows) < MIN_ROWS:
        tips.append({"code": "few_rows", "rows": len(rows), "min": MIN_ROWS})
    if rows and languages["lo"] * 2 < len(rows):
        tips.append({"code": "few_lao", "lao": languages["lo"], "rows": len(rows)})
    duplicates_ = duplicates(folder)
    if repeated or near:
        tips.append({"code": "repeats", "count": repeated + len(near)})
    if short:
        tips.append({"code": "short", "count": len(short)})
    return {
        "rows": len(rows),
        "truncated": len(rows) >= MAX_ROWS,
        "languages": languages,
        "lengths": lengths,
        "files": files,
        "repeated": repeated,
        "duplicates": duplicates_,  # the whole conversation the same: Remove repeats takes them out
        "near": {"checked": checked, "count": len(near), "examples": near[:5]},
        "short": {"count": len(short), "examples": short[:5]},
        "tips": tips,
    }
