"""What goes into a prompt, and keeping reference text inside the context (Phase 13).

Every reply records how many characters each part of the prompt took (the chat's instructions,
the conversation, attached files, memories, corrected answers, documents, web pages, the answer
layout, a skill, the Agent's instructions). The app shows them as shares of the provider's own
prompt token count, so you can see what makes a reply slow.

When the chat's context size is known, reference text (document excerpts and web pages) is cut
to what still fits; the conversation and the instructions are never cut. Sizes are estimated
from characters (CHARS_PER_TOKEN, a heuristic that errs towards cutting a little too much for
English and about right for Lao and Thai).
"""

from ..rag.whole import CHARS_PER_TOKEN

USE_SHARE = 0.85  # of the context; the rest is a margin for the estimate
ANSWER_TOKENS = 1024  # room kept for the answer when the chat sets no max tokens
MIN_ITEM_CHARS = 300  # a shorter piece is dropped instead of kept as a stub
CUT_NOTE = "\n[cut to fit the context]"

PARTS = (
    "system",
    "conversation",
    "attachments",
    "memory",
    "corrections",
    "examples",
    "documents",
    "web",
    "style",
    "skill",
    "agent",
)


def system_chars(history: list[dict]) -> int:
    return len(history[0]["content"]) if history and history[0]["role"] == "system" else 0


def message_chars(history: list[dict]) -> int:
    return sum(len(m["content"]) for m in history if m["role"] != "system" and isinstance(m.get("content"), str))


def room_for_references(context_tokens: int | None, used_chars: int, max_tokens: int | None) -> int | None:
    """Characters left for reference text, or None when the context size is unknown."""
    if not context_tokens:
        return None
    usable = int(context_tokens * USE_SHARE) - (max_tokens or ANSWER_TOKENS)
    return max(0, usable * CHARS_PER_TOKEN - used_chars)


def fit(items: list[dict], room: int | None) -> tuple[list[dict], bool]:
    """Reference items cut to `room` characters in total (each a fair share, in order); pieces
    too short to help are dropped. Returns (items, whether anything was cut)."""
    if room is None:
        return items, False
    total = sum(len(i["text"]) for i in items)
    if total <= room:
        return items, False
    out: list[dict] = []
    left = room
    for n, item in enumerate(items):
        share = left // max(1, len(items) - n)
        text = item["text"]
        if len(text) > share:
            text = text[: max(0, share - len(CUT_NOTE))].rstrip() + CUT_NOTE
        if len(text) >= MIN_ITEM_CHARS:
            out.append({**item, "text": text})
            left -= len(text)
    return out, True
