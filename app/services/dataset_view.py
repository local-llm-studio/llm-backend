"""Read-only view of an AI's training data: the source files the app collects and the last
prepared split (train / val / test), one page at a time.

Files are streamed line by line (never loaded whole). Problems are judged with the same rules
training/prepare.py applies, so what is flagged here is what prepare would drop.
"""

import json
import unicodedata
from pathlib import Path
from typing import Any

from training import prepare

from ..errors import AppError
from ..models import AIProfile
from .myai import SOURCE_DIR, SOURCE_FILE, file_in

SPLITS = ("train", "val", "test")
MAX_LIMIT = 100
MAX_QUERY = 200
# prepare.py's default --max-chars (the app runs prepare without the option)
MAX_CHARS = 8000
# a very long message is cut in the list; the full text stays in the file
MAX_CONTENT = 20_000


def resolve(profile: AIProfile, file: str) -> Path:
    """`train` / `val` / `test` (the last split) or a source file name. Nothing else."""
    if file in SPLITS:
        path = file_in(profile, f"datasets/{file}.jsonl")
    elif SOURCE_FILE.fullmatch(file):
        path = file_in(profile, f"{SOURCE_DIR}/{file}")
    else:
        raise AppError("DATASET_INVALID")
    if not path.is_file():
        raise AppError("DATASET_FILE_MISSING", 404, file=file)
    return path


def _fold(text: str) -> str:
    # NFC so Lao / Thai typed in another order still match; casefold for Latin
    return unicodedata.normalize("NFC", text).casefold()


def _cut(messages: list[Any]) -> tuple[list[dict[str, Any]], bool]:
    out, cut = [], False
    for m in messages:
        if isinstance(m, dict) and isinstance(m.get("content"), str):
            content = m["content"]
            if len(content) > MAX_CONTENT:
                content, cut = content[:MAX_CONTENT], True
            out.append({"role": str(m.get("role")), "content": content})
        else:
            out.append({"role": "?", "content": json.dumps(m, ensure_ascii=False)[:MAX_CONTENT]})
    return out, cut


def _answer_language(messages: list[Any] | None) -> str | None:
    """lo / th / en / other: the language of the last answer (dataset_import.language)."""
    from .dataset_import import language

    answers = [m.get("content") for m in messages or [] if isinstance(m, dict) and m.get("role") == "assistant"]
    return language(answers[-1]) if answers and isinstance(answers[-1], str) else None


def rows(
    profile: AIProfile,
    file: str,
    query: str = "",
    offset: int = 0,
    limit: int = 25,
    problems_only: bool = False,
    answer_lang: str = "",
) -> dict[str, Any]:
    """`answer_lang` (lo / th / en / other) keeps only rows whose last answer is in that language."""
    path = resolve(profile, file)
    limit = max(1, min(limit, MAX_LIMIT))
    offset = max(0, offset)
    needle = _fold(query.strip()[:MAX_QUERY])
    seen: dict[str, int] = {}  # content hash -> first line, for duplicates
    counts: dict[str, int] = {}
    page: list[dict[str, Any]] = []
    total = matches = 0
    with path.open(encoding="utf-8-sig", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            total += 1
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            messages = prepare.to_messages(record) if record is not None else None
            if record is None:
                problem = "invalid_json"
            elif messages is None:
                problem = "unrecognised"
            else:
                problem = prepare.problem(messages, MAX_CHARS)
            duplicate_of = None
            if problem is None and messages is not None:
                h = prepare.content_hash(prepare.normalise(messages))
                if h in seen:
                    problem, duplicate_of = "duplicate", seen[h]
                else:
                    seen[h] = line_no
            if problem:
                counts[problem] = counts.get(problem, 0) + 1
            if problems_only and not problem:
                continue
            if answer_lang and _answer_language(messages) != answer_lang:
                continue
            if needle:
                text = (
                    " ".join(
                        m.get("content", "")
                        for m in messages
                        if isinstance(m, dict) and isinstance(m.get("content"), str)
                    )
                    if messages
                    else line
                )
                if needle not in _fold(text):
                    continue
            matches += 1
            if offset < matches <= offset + limit:
                shown, cut = _cut(messages) if messages else ([], False)
                meta = record.get("meta") if isinstance(record, dict) and isinstance(record.get("meta"), dict) else None
                page.append(
                    {
                        "line": line_no,
                        "messages": shown,
                        "raw": None if messages else line.strip()[:MAX_CONTENT],
                        "meta": meta,
                        "problem": problem,
                        "duplicate_of": duplicate_of,
                        "truncated": cut,
                    }
                )
    return {
        "file": file,
        "total": total,
        "matches": matches,
        "offset": offset,
        "limit": limit,
        "problems": counts,
        "rows": page,
    }


def files(profile: AIProfile) -> list[dict[str, Any]]:
    """What can be viewed: the last split's files, then the source files."""
    out = []
    for name in SPLITS:
        p = Path(profile.folder) / "datasets" / f"{name}.jsonl"
        if p.is_file():
            out.append({"name": name, "kind": "split", "bytes": p.stat().st_size})
    folder = Path(profile.folder) / SOURCE_DIR
    for p in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        if SOURCE_FILE.fullmatch(p.name):
            out.append({"name": p.name, "kind": "source", "bytes": p.stat().st_size})
    return out


# --- Changing one row of a source file (the split is made again by prepare) --------------------


def change_row(
    profile: AIProfile, file: str, line: int, original: list[dict[str, Any]], messages: list[dict[str, Any]] | None
) -> None:
    """Replace (messages) or delete (None) the conversation on `line` of a source file. The row
    must still hold `original` (as the viewer showed it), so a file changed meanwhile is not
    edited in the wrong place; its "meta" is kept, with the time it was edited."""
    from .myai import NL, check_messages

    if not SOURCE_FILE.fullmatch(file):
        raise AppError("DATASET_INVALID")  # the split is made by prepare: change the sources
    path = resolve(profile, file)
    lines = path.read_text(encoding="utf-8-sig").split(NL)
    if not 1 <= line <= len(lines) or not lines[line - 1].strip():
        raise AppError("DATASET_ROW_CHANGED", 409, line=line)
    try:
        record = json.loads(lines[line - 1])
    except ValueError as e:
        raise AppError("DATASET_ROW_CHANGED", 409, line=line) from e
    shown, _ = _cut(prepare.to_messages(record) or [])
    if shown != [{"role": m.get("role"), "content": m.get("content")} for m in original]:
        raise AppError("DATASET_ROW_CHANGED", 409, line=line)
    if messages is None:
        del lines[line - 1]
    else:
        check_messages(messages)
        meta = record.get("meta") if isinstance(record, dict) and isinstance(record.get("meta"), dict) else {}
        from ..models import now

        lines[line - 1] = json.dumps(
            {"messages": messages, "meta": {**meta, "edited_at": now().isoformat()}}, ensure_ascii=False
        )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(NL.join(lines), encoding="utf-8", newline=NL)
    tmp.replace(path)
