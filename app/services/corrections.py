"""Corrected answers: matching them to new questions, and exporting training data.

Local models do not learn from chats. Instead, when a chat has "use corrections" on, the
enabled corrections whose question is most similar to the new question are added to the
system prompt, so the model sees the right answer before it replies. The same data can be
exported as JSONL (chat-message format) for fine-tuning outside the app.

Similarity is the Dice coefficient over character trigrams. It needs no word splitting, so it
works for Lao and Thai (no spaces between words) as well as English.
"""

import json
import re
from datetime import date, datetime, time

from sqlmodel import Session, col, select

from ..models import Chat, Correction, Message
from . import chat_tree
from .redact import redact

MAX_EXAMPLES = 3
MIN_SCORE = 0.35
MAX_EXAMPLE_CHARS = 6000  # total question + answer text added to one request

INSTRUCTION = (
    "The user has corrected some of your earlier answers. If the new question is the same as or "
    "similar to a question below, answer it the way the corrected answer does (facts, wording and "
    "language). Ignore corrections that are not relevant to the new question."
)

_PUNCT = re.compile(r"[\s\W_]+", re.UNICODE)


def _normalize(text: str) -> str:
    return _PUNCT.sub(" ", text.lower()).strip()


def _trigrams(text: str) -> set[str]:
    t = _normalize(text)
    if len(t) < 3:
        return {t} if t else set()
    return {t[i : i + 3] for i in range(len(t) - 2)}


def similarity(a: str, b: str) -> float:
    ta, tb = _trigrams(a), _trigrams(b)
    if not ta or not tb:
        return 0.0
    return 2 * len(ta & tb) / (len(ta) + len(tb))


def find_matches(session: Session, question: str, limit: int = MAX_EXAMPLES) -> list[Correction]:
    """The enabled corrections most similar to `question`, best first."""
    if not question.strip():
        return []
    target = _trigrams(question)
    scored = []
    for c in session.exec(select(Correction).where(Correction.enabled == True)):  # noqa: E712
        tc = _trigrams(c.question)
        if not tc or not target:
            continue
        score = 2 * len(target & tc) / (len(target) + len(tc))
        if score >= MIN_SCORE:
            scored.append((score, c.updated_at, c))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    out, used = [], 0
    for _, _, c in scored[:limit]:
        size = len(c.question) + len(c.corrected_answer)
        if out and used + size > MAX_EXAMPLE_CHARS:
            break
        out.append(c)
        used += size
    return out


def with_examples(history: list[dict], matches: list[Correction]) -> list[dict]:
    """Add the corrections to the system message (one system message: some chat templates
    reject a second one)."""
    if not matches:
        return history
    block = "\n\n".join(
        f"### Correction {i}\nQuestion: {c.question}\nCorrect answer: {c.corrected_answer}"
        for i, c in enumerate(matches, 1)
    )
    text = f"{INSTRUCTION}\n\n{block}"
    if history and history[0]["role"] == "system":
        return [{"role": "system", "content": f"{history[0]['content']}\n\n{text}"}, *history[1:]]
    return [{"role": "system", "content": text}, *history]


def to_dict(c: Correction, chat_title: str | None = None) -> dict:
    return {
        "id": c.id,
        "message_id": c.message_id,
        "chat_id": c.chat_id,
        "chat_title": chat_title,
        "question": c.question,
        "original_answer": c.original_answer,
        "corrected_answer": c.corrected_answer,
        "kind": c.kind,
        "note": c.note,
        "enabled": c.enabled,
        "model": c.model,
        "provider": c.provider,
        "created_at": c.created_at.isoformat(),
        "updated_at": c.updated_at.isoformat(),
    }


def for_message(session: Session, message_id: str) -> Correction | None:
    return session.exec(select(Correction).where(Correction.message_id == message_id)).first()


# ---- dataset export (JSONL) ----


def _in_range(when: datetime, date_from: date | None, date_to: date | None) -> bool:
    w = when.replace(tzinfo=None)
    if date_from and w < datetime.combine(date_from, time.min):
        return False
    return not (date_to and w > datetime.combine(date_to, time.max))


def dataset(
    session: Session,
    sources: list[str],
    date_from: date | None = None,
    date_to: date | None = None,
    redact_text: bool = True,
    include_system: bool = False,
) -> tuple[str, int]:
    """JSONL lines of {"messages": [...]}. Returns (text, number of examples).

    - corrections: the question and the corrected answer (enabled corrections only).
    - thumbs_up: the conversation up to an answer rated good, with that answer last. An
      answer that also has a correction is exported once, from the correction.
    - all_chats: each chat's current version (its active path) up to its last answer; the date
      filter uses the chat's creation date.
    """
    clean = redact if redact_text else (lambda s: s)
    lines: list[dict] = []
    enabled = list(
        session.exec(select(Correction).where(Correction.enabled == True).order_by(col(Correction.created_at)))  # noqa: E712
    )
    corrected_ids = {c.message_id for c in enabled if c.message_id}

    if "corrections" in sources:
        for c in enabled:
            if not _in_range(c.created_at, date_from, date_to):
                continue
            pair = [
                {"role": "user", "content": clean(c.question)},
                {"role": "assistant", "content": clean(c.corrected_answer)},
            ]
            lines.append({"messages": pair})

    if "thumbs_up" in sources:
        rated = session.exec(
            select(Message)
            .where(Message.role == "assistant", Message.rating == 1, Message.status == "complete")
            .order_by(col(Message.created_at))
        )
        for m in rated:
            if m.id in corrected_ids or not m.content or not _in_range(m.created_at, date_from, date_to):
                continue
            chat = session.get(Chat, m.chat_id)
            if chat is None:
                continue
            history = chat_tree.history_for_model(chat, chat_tree.path_to(session, m.id))
            if not include_system:
                history = [h for h in history if h["role"] != "system"]
            lines.append({"messages": [{**h, "content": clean(h["content"])} for h in history]})

    if "all_chats" in sources:
        for chat in session.exec(select(Chat).where(Chat.kind == "chat").order_by(col(Chat.created_at))):
            if not _in_range(chat.created_at, date_from, date_to):
                continue
            history = chat_tree.history_for_model(chat, chat_tree.path_to(session, chat.active_leaf_id))
            if not include_system:
                history = [h for h in history if h["role"] != "system"]
            while history and history[-1]["role"] != "assistant":  # a question with no answer yet
                history.pop()
            if any(h["role"] == "assistant" for h in history):
                lines.append({"messages": [{**h, "content": clean(h["content"])} for h in history]})

    text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
    return text, len(lines)
