"""Training data from a file the user picked (Excel, CSV or JSONL) or typed in by hand, and the
checks shown before it is saved: empty rows, questions already in the data, answers too long for
training, and the language of each answer (Lao / Thai / English).

The file comes from the user but may have come from anywhere: its size is capped, Excel is read
with zip + defusedxml (rag.parse), and nothing in it is run or followed.
"""

import csv
import io
import json
import re
from pathlib import Path, PurePath
from typing import Any

from ..errors import AppError
from ..models import AIProfile
from ..rag import parse
from . import myai as service

MAX_BYTES = 20 * 1024 * 1024
MAX_ROWS = 20_000
SAMPLE_ROWS = 5
MAX_CELL = 50_000  # characters of one question or answer, as the record form allows
EXTENSIONS = {".xlsx", ".csv", ".jsonl"}
DEFAULT_LENGTH = 512  # tokens: the training form's default
TOKEN_CHARS = 2  # rough characters per token for Lao and Thai (English is about 4): errs on the long side
LAO = re.compile(r"[຀-໿]")
THAI = re.compile(r"[฀-๿]")
LATIN = re.compile(r"[A-Za-z]")
# column titles that probably hold the question / answer / system text
GUESS = {
    "question": ("question", "prompt", "input", "instruction", "user", "ຄຳຖາມ", "คำถาม", "q"),
    "answer": ("answer", "response", "output", "completion", "assistant", "ຄຳຕອບ", "คำตอบ", "a"),
    "system": ("system", "system prompt", "ຄຳສັ່ງລະບົບ", "คำสั่งระบบ"),
}


def file_kind(filename: str) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext not in EXTENSIONS:
        raise AppError("FILE_TYPE_NOT_SUPPORTED", ext=ext or "?")
    return ext


def read_table(filename: str, data: bytes) -> tuple[list[list[str]], list[list[dict[str, str]]] | None]:
    """The file as rows of cells, or (for JSONL of {"messages": [...]}) as conversations."""
    if len(data) > MAX_BYTES:
        raise AppError("FILE_TOO_LARGE", limit=MAX_BYTES)
    ext = file_kind(filename)
    if ext == ".xlsx":
        for _name, rows, _more in parse.xlsx_sheets(data, max_rows=MAX_ROWS + 1):
            return rows, None  # the first sheet
        return [], None
    text = parse._text(data)
    if ext == ".csv":
        sample = text[:4096]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = [[c.strip() for c in row] for row in csv.reader(io.StringIO(text), dialect)]
        return [r for r in rows if any(r)][: MAX_ROWS + 1], None
    return _jsonl(text)


def _jsonl(text: str) -> tuple[list[list[str]], list[list[dict[str, str]]] | None]:
    objects = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            raise AppError("DATASET_INVALID", line=len(objects) + 1) from e
        if not isinstance(obj, dict):
            raise AppError("DATASET_INVALID", line=len(objects) + 1)
        objects.append(obj)
        if len(objects) > MAX_ROWS:
            break
    if objects and all(
        isinstance(o.get("messages"), list) and all(isinstance(m, dict) for m in o["messages"]) for o in objects
    ):
        conversations = [
            [{"role": str(m.get("role", "")), "content": str(m.get("content", ""))} for m in o["messages"]]
            for o in objects
        ]
        return [], conversations
    # flat objects: their keys become the columns (title row first)
    keys: list[str] = []
    for o in objects:
        keys += [k for k in o if k not in keys]
    return [keys] + [["" if o.get(k) is None else str(o.get(k)) for k in keys] for o in objects], None


def guess_columns(header: list[str]) -> dict[str, int]:
    """Which column is the question, the answer and the system text, from the column titles."""
    names = [h.strip().casefold() for h in header]
    found: dict[str, int] = {}
    for role, words in GUESS.items():
        for i, name in enumerate(names):
            if name in words and i not in found.values():
                found[role] = i
                break
    return found


def to_conversations(
    rows: list[list[str]], question: int, answer: int, system: int | None
) -> list[list[dict[str, str]]]:
    """Rows (without the title row) as question → answer conversations; missing cells are empty."""

    def cell(row: list[str], i: int | None) -> str:
        return (row[i] if i is not None and 0 <= i < len(row) else "").strip()[:MAX_CELL]

    out = []
    for row in rows:
        messages = []
        if cell(row, system):
            messages.append({"role": "system", "content": cell(row, system)})
        messages.append({"role": "user", "content": cell(row, question)})
        messages.append({"role": "assistant", "content": cell(row, answer)})
        out.append(messages)
    return out


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


norm_question = _norm  # a question as it is compared: spacing and case do not count


def _question(messages: list[dict[str, Any]]) -> str:
    users = [m.get("content", "") for m in messages if m.get("role") == "user"]
    return _norm(str(users[-1])) if users else ""


def language(text: str) -> str:
    """lo / th / en / other: the script with the most letters."""
    lao, thai, latin = len(LAO.findall(text)), len(THAI.findall(text)), len(LATIN.findall(text))
    if not lao + thai + latin:
        return "other"
    return max((lao, "lo"), (thai, "th"), (latin, "en"))[1]


def existing_questions(profile: AIProfile) -> set[str]:
    """The questions already in the AI's source files."""
    folder = Path(profile.folder) / service.SOURCE_DIR
    seen: set[str] = set()
    for p in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        with p.open(encoding="utf-8-sig") as f:
            for line in f:
                try:
                    q = _question(json.loads(line).get("messages") or [])
                except (ValueError, AttributeError):
                    continue
                if q:
                    seen.add(q)
    return seen


def training_length(profile: AIProfile) -> int:
    """The training length (tokens) of the AI's newest run, as the user last set it; else the
    training form's default."""
    runs = sorted((Path(profile.folder) / "training").glob("run-*/config.json"), reverse=True)
    for path in runs:
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("max_seq_length")
        except (OSError, ValueError):
            continue
        if isinstance(value, int) and value > 0:
            return value
    return DEFAULT_LENGTH


def check(
    profile: AIProfile, conversations: list[list[dict[str, Any]]], max_seq_length: int | None = None
) -> dict[str, Any]:
    """What would be saved and what would be left out, with a reason per row (1-based). Long rows
    are judged against `max_seq_length`, by default the AI's last training length."""
    if max_seq_length is None:
        max_seq_length = training_length(profile)
    seen = existing_questions(profile)
    in_file: dict[str, int] = {}
    keep: list[int] = []
    rows: list[dict[str, Any]] = []
    languages = {"lo": 0, "th": 0, "en": 0, "other": 0}
    counts = {"empty": 0, "duplicate_file": 0, "duplicate_data": 0, "long": 0, "invalid": 0}
    for i, messages in enumerate(conversations):
        try:
            service.check_messages(messages)
        except AppError:
            empty = not all(str(m.get("content", "")).strip() for m in messages)
            problem = "empty" if empty else "invalid"
            counts[problem] += 1
            rows.append({"row": i + 1, "problem": problem})
            continue
        q = _question(messages)
        if q in seen:
            counts["duplicate_data"] += 1
            rows.append({"row": i + 1, "problem": "duplicate_data"})
            continue
        if q in in_file:
            counts["duplicate_file"] += 1
            rows.append({"row": i + 1, "problem": "duplicate_file", "of": in_file[q]})
            continue
        in_file[q] = i + 1
        keep.append(i)
        languages[language(messages[-1]["content"])] += 1
        if sum(len(m["content"]) for m in messages) // TOKEN_CHARS > max_seq_length:
            counts["long"] += 1  # kept: training cuts it, the user is told
            rows.append({"row": i + 1, "problem": "long"})
    return {
        "total": len(conversations),
        "ok": len(keep),
        "counts": counts,
        "languages": languages,
        "problems": rows[:200],
        "keep": keep,
        "max_seq_length": max_seq_length,
    }


def safe_name(filename: str) -> str:
    """import-<stem>.jsonl, with only the characters a source file name may have."""
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", PurePath(filename).stem).strip("-.")[:60] or "file"
    return f"import-{stem}.jsonl"


# --- What a run was trained on, for "continue training" ----------------------------------------

SEEN_FILE = "seen.json"  # in training/<run>/: hashes of the questions of its train split


def question_key(text: str) -> str:
    import hashlib

    return hashlib.sha1(_norm(text).encode("utf-8")).hexdigest()[:16]


def split_keys(path: Path) -> list[str]:
    """The question hashes of a prepared split (datasets/train.jsonl)."""
    keys = []
    if path.is_file():
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                try:
                    q = _question(json.loads(line).get("messages") or [])
                except (ValueError, AttributeError):
                    continue
                if q:
                    keys.append(question_key(q))
    return keys


def write_seen(folder: Path, run_dir: Path) -> None:
    """Kept with each SFT run: which questions it trains on (hashes only, not the text)."""
    keys = sorted(set(split_keys(folder / "datasets" / "train.jsonl")))
    (run_dir / SEEN_FILE).write_text(json.dumps({"questions": keys}), encoding="utf-8")


def seen_by_run(folder: Path, run: str) -> set[str] | None:
    """The questions a run trained on; for a run older than seen.json, the current train split
    when it is still the very file the run used (same SHA-256). None: not known."""
    import hashlib

    run_dir = folder / "training" / run
    try:
        return set(json.loads((run_dir / SEEN_FILE).read_text(encoding="utf-8"))["questions"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        want = (config.get("data_snapshot") or {})["train.jsonl"]["sha256"]
        train = folder / "datasets" / "train.jsonl"
        if hashlib.sha256(train.read_bytes()).hexdigest() == want:
            return set(split_keys(train))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def new_since(profile: AIProfile, run: str) -> dict[str, Any]:
    """How many questions of the AI's data the run has not trained on yet."""
    seen = seen_by_run(Path(profile.folder), run)
    now = {question_key(q) for q in existing_questions(profile)}
    if seen is None:
        return {"known": False, "total": len(now)}
    return {"known": True, "total": len(now), "new": len(now - seen), "seen": len(now & seen)}
