"""Training data reworked by a bigger model (the teacher), as drafts the user reads before they
count, like the drafts it writes from a topic (teacher_data):

- translate: rows whose answer is in another language (Thai, say) are written again in Lao; an
  accepted draft replaces its row in the source file (it still holds what was shown, or nothing
  changes);
- rephrase: other ways to ask each question, with the row's own answer; accepted drafts are new
  rows (more ways of asking teach the meaning rather than one sentence).

The teacher is one of the user's own chat models (LM Studio or Ollama on this PC).
"""

import json
import re
from pathlib import Path
from typing import Any

from ..errors import AppError
from .dataset_import import language
from .myai import SOURCE_DIR, SOURCE_FILE

MODES = ("translate", "rephrase")
MAX_ROWS = 50  # rows of one file reworked in one go
REPHRASINGS = 3  # other ways to ask each question
LANG_NAMES = {"lo": "Lao (Lao script)", "th": "Thai (Thai script)", "en": "English"}

TRANSLATE_PROMPT = """Translate this question and its answer into {target}. Keep the meaning, names and \
numbers; write natural {target}, not word by word. Reply with JSON only: {{"question": "...", "answer": "..."}}

Question: {question}
Answer: {answer}"""

REPHRASE_PROMPT = """Write {n} other ways a person could ask this question, in the same language as the \
question, with the same meaning (different words and order, short and natural). Reply with a JSON \
list of strings only.

Question: {question}"""


def source_rows(folder: Path, file: str) -> list[tuple[int, list[dict[str, str]]]]:
    """(line, messages) of each conversation of a source file (a question, then an answer)."""
    if not SOURCE_FILE.fullmatch(file):
        raise AppError("DATASET_INVALID")
    path = folder / SOURCE_DIR / file
    if not path.is_file():
        raise AppError("DATASET_FILE_MISSING", 404, file=file)
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").split("\n"), 1):
        try:
            messages = json.loads(line).get("messages")
        except (ValueError, AttributeError):
            continue
        if (
            isinstance(messages, list)
            and messages
            and all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in messages)
            and messages[-1].get("role") == "assistant"
            and any(m.get("role") == "user" for m in messages)
        ):
            out.append((n, [{"role": str(m["role"]), "content": m["content"]} for m in messages]))
    return out


def pick(rows: list[tuple[int, list[dict[str, str]]]], mode: str, target: str, limit: int):
    """The rows to rework: for translate, those whose answer is not in the target language."""
    if mode == "translate":
        rows = [(n, m) for n, m in rows if language(m[-1]["content"]) not in (target, "other")]
    return rows[:limit]


def question_of(messages: list[dict[str, str]]) -> str:
    return next(m["content"] for m in reversed(messages) if m["role"] == "user")


def _json(reply: str, open_char: str, close_char: str) -> Any:
    text = reply.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start, end = text.find(open_char), text.rfind(close_char)
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except ValueError:
        return None


def parse_translation(reply: str) -> dict[str, str] | None:
    data = _json(reply, "{", "}")
    if not isinstance(data, dict):
        return None
    q, a = str(data.get("question", "")).strip(), str(data.get("answer", "")).strip()
    return {"question": q, "answer": a} if q and a and len(q) <= 4000 and len(a) <= 20000 else None


def parse_rephrasings(reply: str) -> list[str]:
    data = _json(reply, "[", "]")
    if not isinstance(data, list):
        return []
    return [s.strip() for s in data if isinstance(s, str) and 0 < len(s.strip()) <= 4000][:REPHRASINGS]


async def rework_row(provider: Any, model: str, mode: str, target: str, messages: list[dict[str, str]]):
    """The drafts for one row: a translation, or rephrased questions with the row's answer."""
    from .teacher_data import TEACHER_TOKENS

    question, answer = question_of(messages), messages[-1]["content"]
    if mode == "translate":
        prompt = TRANSLATE_PROMPT.format(target=LANG_NAMES[target], question=question, answer=answer)
        reply = await provider.complete(model, [{"role": "user", "content": prompt}], max_tokens=TEACHER_TOKENS)
        pair = parse_translation(reply)
        return [pair] if pair else []
    prompt = REPHRASE_PROMPT.format(n=REPHRASINGS, question=question)
    reply = await provider.complete(model, [{"role": "user", "content": prompt}], max_tokens=TEACHER_TOKENS)
    return [{"question": q, "answer": answer} for q in parse_rephrasings(reply)]


def replace_row(folder: Path, file: str, line: int, original: list[dict[str, str]], record: dict[str, Any]) -> None:
    """Put `record` in place of `line` of a source file, if that line still holds `original`."""
    if not SOURCE_FILE.fullmatch(file):
        raise AppError("DATASET_INVALID")
    path = folder / SOURCE_DIR / file
    lines = path.read_text(encoding="utf-8-sig").split("\n") if path.is_file() else []
    try:
        old = json.loads(lines[line - 1])
        same = [{"role": m["role"], "content": m["content"]} for m in old["messages"]] == original
    except (IndexError, ValueError, KeyError, TypeError):
        same = False
    if not same:
        raise AppError("DATASET_ROW_CHANGED", 409, line=line)
    meta = old.get("meta") if isinstance(old.get("meta"), dict) else {}
    lines[line - 1] = json.dumps({**record, "meta": {**meta, **record.get("meta", {})}}, ensure_ascii=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    tmp.replace(path)
