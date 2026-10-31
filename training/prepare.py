"""Prepare a dataset the way fine-tuning is normally done: conversations in the chat
"messages" format, cleaned, de-duplicated, and split into train / val / test with a fixed seed.
The test split is kept for evaluation only and never shares a record with train.

Input: JSONL files. Each line is one of
  {"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}, ...]}
      (what Review answers > Export dataset writes)
  {"instruction": ..., "input": ..., "output": ...}   (Alpaca style)
  {"prompt": ..., "response": ...} / {"input": ..., "output": ...} / {"question": ..., "answer": ...}

Output in <AI folder>/datasets/: train.jsonl, val.jsonl, test.jsonl and card.json (counts,
sources, seed, problems found, languages by script).

  python -m training.prepare --ai <AI folder> --input data.jsonl [--input more.jsonl]
         [--exclude eval.jsonl] [--val 0.1] [--test 0.1] [--seed 3407] [--max-chars 8000]
         [--mix general.jsonl --mix-share 0.1] [--no-lao-normalize]

--mix: general conversations the base model answered itself ("replay"). They are added
to the train split only, as --mix-share of it, so the model keeps what it could already do; val
and test stay the AI's own data.

Lao text gets one written form (training/lao_text.py: ຫລ -> ຫຼ, ຫນ -> ໜ, ຫມ -> ໝ, ໍ + າ -> ຳ, no
zero-width spaces) unless --no-lao-normalize; the card counts the spots changed.
"""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from . import lao_text
from .common import emit, fail, inside, load_ai, write_json

ROLES = {"system", "user", "assistant"}
SCRIPTS = {"lo": re.compile(r"[຀-໿]"), "th": re.compile(r"[฀-๿]"), "latin": re.compile(r"[A-Za-z]")}
PAIR_KEYS = (("prompt", "response"), ("prompt", "reference"), ("input", "output"), ("question", "answer"))


def to_messages(record: Any) -> list[dict[str, str]] | None:
    """One record in any accepted shape → a list of chat messages, or None if not recognised."""
    if not isinstance(record, dict):
        return None
    if isinstance(record.get("messages"), list):
        return record["messages"]
    if "instruction" in record and "output" in record:
        question = str(record["instruction"]).strip()
        if str(record.get("input") or "").strip():
            question += "\n\n" + str(record["input"]).strip()
        return [{"role": "user", "content": question}, {"role": "assistant", "content": str(record["output"])}]
    for q, a in PAIR_KEYS:
        if q in record and a in record:
            return [{"role": "user", "content": str(record[q])}, {"role": "assistant", "content": str(record[a])}]
    if "prompt" in record:  # an evaluation item without an answer (used with --exclude)
        return [{"role": "user", "content": str(record["prompt"])}]
    return None


def problem(messages: list[dict[str, Any]], max_chars: int) -> str | None:
    """Why a conversation cannot be used for training, or None."""
    if not messages:
        return "empty"
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            return "bad_message"
        if not m["content"].strip():
            return "empty_message"
    if messages[-1]["role"] != "assistant":
        return "no_final_answer"
    if not any(m["role"] == "user" for m in messages):
        return "no_question"
    if sum(len(m["content"]) for m in messages) > max_chars:
        return "too_long"
    return None


LAO_NORMALIZE = True  # main() turns it off with --no-lao-normalize


def normalise(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    # NFC (and one Lao spelling) so the same text typed differently counts as the same record
    def clean(text: str) -> str:
        return (lao_text.normalize(text) if LAO_NORMALIZE else unicodedata.normalize("NFC", text)).strip()

    return [{"role": m["role"], "content": clean(m["content"])} for m in messages]


def content_hash(messages: list[dict[str, str]]) -> str:
    key = "\x1e".join(f"{m['role']}\x1f{' '.join(m['content'].split()).lower()}" for m in messages)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def question_hash(messages: list[dict[str, str]]) -> str:
    """The conversation without its final answer: the same question must not be in train and test."""
    return content_hash(messages[:-1])


def scripts(text: str) -> list[str]:
    return [name for name, rx in SCRIPTS.items() if rx.search(text)]


def read_jsonl(path: Path) -> list[tuple[int, Any]]:
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append((n, json.loads(line)))
                except ValueError:
                    rows.append((n, None))
    return rows


def split(
    records: list[dict[str, Any]], val: float, test: float, seed: int, keep: dict[str, list[str]] | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Group by question so a question and its other answers never cross splits; shuffle the
    groups with a fixed seed (same input + seed → same split). With `keep` (a locked split) its
    validation and test questions stay where they were and every other question is trained on:
    runs made as the data grows are measured on the same questions."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(r["question_hash"], []).append(r)
    if keep is not None:
        held = {name: set(keep.get(name) or []) for name in ("val", "test")}
        parts = {
            "test": [k for k in sorted(groups) if k in held["test"]],
            "val": [k for k in sorted(groups) if k in held["val"] and k not in held["test"]],
        }
        parts["train"] = [k for k in sorted(groups) if k not in held["val"] | held["test"]]
        return {name: [r for k in ks for r in groups[k]] for name, ks in parts.items()}
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_test = round(len(keys) * test)
    n_val = round(len(keys) * val)
    if len(keys) >= 3:  # keep at least one group in each non-empty split
        n_test = max(n_test, 1) if test > 0 else 0
        n_val = max(n_val, 1) if val > 0 else 0
    parts = {"test": keys[:n_test], "val": keys[n_test : n_test + n_val], "train": keys[n_test + n_val :]}
    return {name: [r for k in ks for r in groups[k]] for name, ks in parts.items()}


MAX_WEIGHT = 3  # a file's rows are trained on at most this many times
NEAR_DUPLICATE = 0.9  # character 3-gram Dice similarity of two questions
NEAR_MAX_PAIRS = 200_000_000  # train x test comparisons; past this the check is skipped and said so


def _trigrams(text: str) -> set[str]:
    t = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()
    return {t[i : i + 3] for i in range(max(len(t) - 2, 1))} if t else set()


def _question(record: dict[str, Any]) -> str:
    return next((m["content"] for m in record["messages"] if m.get("role") == "user"), "")


def near_duplicates(train: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    """Test questions that are almost the same as a training question (exact ones never cross the
    split): they make the test look better than it is. Reported, not removed."""
    if len(train) * len(test) > NEAR_MAX_PAIRS:
        return {"checked": False, "count": 0, "examples": []}
    train_grams = [(_trigrams(_question(r)), _question(r)) for r in train]
    found = []
    for r in test:
        q = _question(r)
        grams = _trigrams(q)
        if not grams:
            continue
        for tg, tq in train_grams:
            if tg and 2 * len(grams & tg) / (len(grams) + len(tg)) >= NEAR_DUPLICATE:
                found.append({"test": q[:120], "train": tq[:120]})
                break
    return {"checked": True, "count": len(found), "examples": found[:5]}


def mix_rows(share: float, records: int, available: int) -> int:
    """How many general rows make `share` of the train split: n / (records + n) = share."""
    if share <= 0 or records <= 0:
        return 0
    return min(available, round(share * records / (1 - share)))


def add_mix(
    parts: dict[str, list[dict[str, Any]]], mix: Path, share: float, seed: int, max_chars: int, banned: set[str]
) -> dict[str, Any]:
    """Add the general rows to train (none whose question is in the data, val, test or eval sets)."""
    taken = {r["question_hash"] for rows in parts.values() for r in rows} | banned
    pool = []
    for _, rec in read_jsonl(mix):
        msgs = to_messages(rec)
        if msgs is None or problem(msgs, max_chars):
            continue
        msgs = normalise(msgs)
        q = question_hash(msgs)
        if q not in taken:
            taken.add(q)
            pool.append({"messages": msgs, "hash": content_hash(msgs), "question_hash": q, "source": "general-mix"})
    n = mix_rows(share, len(parts["train"]), len(pool))
    picked = random.Random(seed).sample(pool, n) if n else []
    parts["train"] = parts["train"] + picked
    return {"share": share, "rows": n, "available": len(pool)}


def prepare(
    inputs: list[Path],
    exclude: list[Path],
    val: float,
    test: float,
    seed: int,
    max_chars: int,
    mix: Path | None = None,
    mix_share: float = 0.0,
    keep: dict[str, list[str]] | None = None,
    weights: dict[str, int] | None = None,
) -> dict[str, Any]:
    problems: Counter[str] = Counter()
    excluded = set()
    for path in exclude:  # e.g. an evaluation set: it must never be trained on
        for _, rec in read_jsonl(path):
            msgs = to_messages(rec)
            if msgs:
                excluded.add(
                    question_hash(normalise(msgs))
                    if msgs[-1].get("role") == "assistant"
                    else content_hash(normalise(msgs))
                )
    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    lao_changes = 0
    for path in inputs:
        for _, rec in read_jsonl(path):
            msgs = to_messages(rec)
            if msgs is None:
                problems["unrecognised"] += 1
                continue
            why = problem(msgs, max_chars)
            if why:
                problems[why] += 1
                continue
            if LAO_NORMALIZE:
                lao_changes += sum(lao_text.changes(m["content"]) for m in msgs)
            msgs = normalise(msgs)
            h, q = content_hash(msgs), question_hash(msgs)
            if h in seen:
                problems["duplicate"] += 1
                continue
            if q in excluded:
                problems["in_excluded_set"] += 1
                continue
            seen.add(h)
            records.append({"messages": msgs, "hash": h, "question_hash": q, "source": path.name})
    parts = split(records, val, test, seed, keep)
    # a file weighted 2 or 3: its training rows are seen that many times (validation and test stay
    # as they are, so they still measure what it learned)
    for name, times in (weights or {}).items():
        extra = [r for r in parts["train"] if r["source"] == name] * (max(1, min(times, MAX_WEIGHT)) - 1)
        parts["train"] = parts["train"] + extra
    general = add_mix(parts, mix, mix_share, seed, max_chars, excluded) if mix and mix_share > 0 else None
    langs: Counter[str] = Counter()
    for r in records:
        for name in scripts(" ".join(m["content"] for m in r["messages"])):
            langs[name] += 1
    train_q = {r["question_hash"] for r in parts["train"]}
    assert not train_q & {r["question_hash"] for r in parts["test"]}, "test overlaps train"
    near = near_duplicates(parts["train"], parts["test"])
    out = {"parts": parts, "problems": dict(problems), "languages": dict(langs), "near_duplicates": near,
           "lao_normalized": {"on": LAO_NORMALIZE, "changes": lao_changes}}  # fmt: skip
    if general:
        out["general_mix"] = general
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ai", required=True, type=Path, help="the AI's folder (holds ai.json)")
    ap.add_argument("--input", required=True, action="append", type=Path)
    ap.add_argument("--exclude", action="append", type=Path, default=[], help="records never to train on (eval sets)")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--max-chars", type=int, default=8000)
    ap.add_argument("--mix", type=Path, default=None, help="general replay conversations (train split only)")
    ap.add_argument("--mix-share", type=float, default=0.0)
    ap.add_argument("--no-lao-normalize", action="store_true", help="keep Lao spellings as typed")
    ap.add_argument(
        "--weight", action="append", default=[], help="FILE=N: that input's training rows N times (1-3)"
    )
    ap.add_argument(
        "--keep", type=Path, default=None, help="a locked split: its val/test questions stay; made from this run if new"
    )
    args = ap.parse_args(argv)
    global LAO_NORMALIZE
    LAO_NORMALIZE = not args.no_lao_normalize
    ai = load_ai(args.ai)
    if not (0 <= args.val < 1 and 0 <= args.test < 1 and args.val + args.test < 1):
        fail("BAD_SPLIT", val=args.val, test=args.test)
    if not 0 <= args.mix_share < 0.5:
        fail("BAD_MIX", share=args.mix_share)
    for path in [*args.input, *args.exclude, *([args.mix] if args.mix else [])]:
        if not path.is_file():
            fail("FILE_NOT_FOUND", path=str(path))
    keep = None
    if args.keep and args.keep.is_file():
        try:
            keep = json.loads(args.keep.read_text(encoding="utf-8"))
        except ValueError:
            fail("BAD_LOCKED_SPLIT", path=str(args.keep))
    weights = {}
    for item in args.weight:
        name, _, times = item.rpartition("=")
        if not name or not times.isdigit():
            fail("BAD_WEIGHT", weight=item)
        weights[name] = int(times)
    result = prepare(
        args.input, args.exclude, args.val, args.test, args.seed, args.max_chars,
        args.mix, args.mix_share, keep, weights,
    )  # fmt: skip
    if args.keep and keep is None:  # the first locked run: its split is the one kept from now on
        held = {name: sorted({r["question_hash"] for r in result["parts"][name]}) for name in ("val", "test")}
        write_json(args.keep, held)
        keep = held
    out = inside(args.ai, "datasets")
    out.mkdir(exist_ok=True)
    counts = {}
    for name, rows in result["parts"].items():
        with inside(out, f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
        counts[name] = len(rows)
    card = {
        "ai_id": ai["id"],
        "counts": counts,
        "seed": args.seed,
        "val": args.val,
        "test": args.test,
        "sources": sorted({p.name for p in args.input}),
        "excluded_files": sorted({p.name for p in args.exclude}),
        "problems": result["problems"],
        "languages_by_script": result["languages"],
        "near_duplicates": result["near_duplicates"],
        **({"general_mix": result["general_mix"]} if "general_mix" in result else {}),
        "lao_normalized": result["lao_normalized"],
        **({"weights": weights} if weights else {}),
        # a locked split: how many of its questions are kept for validation and test
        **({"locked": {name: len(keep.get(name) or []) for name in ("val", "test")}} if keep else {}),
        "note": "Lao quality must be checked by a person who reads Lao before training.",
    }
    write_json(inside(out, "card.json"), card)
    emit("prepared", **card)
    if counts["train"] == 0:
        fail("NO_TRAINING_RECORDS")


if __name__ == "__main__":
    main()
