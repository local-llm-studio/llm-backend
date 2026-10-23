"""Example bank (Phase 16 item 130, SupportTrainning_1.md T1): dynamic few-shot examples.

A chat that uses one of My AIs gets, for each question, the most similar reviewed examples from
that AI's training sources (datasets/source/*.jsonl: what the user added, accepted or exported from
Review) as examples in the system prompt. Questions of the test split and of the evaluation sets
are never used, so a measured score is not flattered. Similarity is the same character-trigram
score as corrections (works for Lao and Thai, which have no spaces), with a total size limit.
It needs no training and works with any model; each answer records which examples it was shown.
"""

import json
from pathlib import Path
from typing import Any

from .corrections import _trigrams

MAX_EXAMPLES = 3
MIN_SCORE = 0.35
MAX_CHARS = 4000  # total question + answer text added to one request

INSTRUCTION = (
    "Below are examples of good answers from this assistant's reviewed data. Answer in the same "
    "style and with the same care. Use an example's content only if the new question really asks "
    "the same thing."
)

_cache: dict[str, tuple[tuple, list[dict[str, Any]]]] = {}


def _questions_in(path: Path) -> set[str]:
    out = set()
    if not path.is_file():
        return out
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            q = _question(r)
            if q:
                out.add(q.strip())
    return out


def _question(record: Any) -> str | None:
    if not isinstance(record, dict):
        return None
    if isinstance(record.get("messages"), list):
        return next(
            (m.get("content") for m in record["messages"] if isinstance(m, dict) and m.get("role") == "user"), None
        )
    return record.get("prompt") or record.get("question")


def _answer(record: dict[str, Any]) -> str | None:
    if isinstance(record.get("messages"), list):
        answers = [m.get("content") for m in record["messages"] if isinstance(m, dict) and m.get("role") == "assistant"]
        return answers[-1] if answers else None
    return record.get("answer") or record.get("response") or record.get("output")


def bank(folder: Path, exclude: Path | None) -> list[dict[str, Any]]:
    """The AI's usable examples (cached until a source file changes)."""
    sources = sorted((folder / "datasets" / "source").glob("*.jsonl"))
    test = folder / "datasets" / "test.jsonl"
    watched = [*sources, test, *([exclude] if exclude else [])]
    key = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in watched if p.is_file())
    cached = _cache.get(str(folder))
    if cached and cached[0] == key:
        return cached[1]
    banned = _questions_in(test) | (_questions_in(exclude) if exclude else set())
    items: list[dict[str, Any]] = []
    for path in sources:
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                q, a = _question(r), _answer(r) if isinstance(r, dict) else None
                if q and a and q.strip() not in banned:
                    items.append({"question": q.strip(), "answer": a.strip(), "grams": _trigrams(q)})
    _cache[str(folder)] = (key, items)
    return items


def find(items: list[dict[str, Any]], question: str) -> list[dict[str, Any]]:
    """The most similar examples, best first, within MAX_EXAMPLES and MAX_CHARS."""
    target = _trigrams(question)
    if not target:
        return []
    scored = []
    for it in items:
        g = it["grams"]
        if not g:
            continue
        score = 2 * len(target & g) / (len(target) + len(g))
        if score >= MIN_SCORE:
            scored.append((score, it))
    scored.sort(key=lambda s: s[0], reverse=True)
    out, used = [], 0
    for score, it in scored[:MAX_EXAMPLES]:
        size = len(it["question"]) + len(it["answer"])
        if out and used + size > MAX_CHARS:
            break
        if size > MAX_CHARS:
            continue
        out.append({"question": it["question"], "answer": it["answer"], "score": round(score, 2)})
        used += size
    return out


def with_examples(history: list[dict], examples: list[dict[str, Any]]) -> list[dict]:
    """The examples in the single system message (some chat templates reject a second one)."""
    if not examples:
        return history
    block = "\n\n".join(
        f"### Example {i}\nQuestion: {e['question']}\nAnswer: {e['answer']}" for i, e in enumerate(examples, 1)
    )
    text = f"{INSTRUCTION}\n\n{block}"
    if history and history[0]["role"] == "system":
        return [{"role": "system", "content": f"{history[0]['content']}\n\n{text}"}, *history[1:]]
    return [{"role": "system", "content": text}, *history]
