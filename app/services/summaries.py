"""Chat titles written by the model, and summaries that keep long chats inside the context.

Both ask the chat's own model for a short answer (Provider.complete). They never block the
chat on failure: a title that cannot be made keeps the first words of the question, and a
summary that cannot be made leaves the history as it was.
"""

import logging
import re

from sqlmodel import Session

from ..errors import AppError
from ..models import Chat, Message
from ..providers.base import ChatParams, Provider

log = logging.getLogger(__name__)

TITLE_MAX = 80
# Reasoning models count their thinking against max_tokens; leave room for it.
TITLE_TOKENS = 512
SUMMARY_TOKENS = 1024
SUMMARY_AT = 0.75  # share of the context window that triggers a summary (after an answer)
SUMMARY_BEFORE = 0.95  # before an answer only when the request would not fit otherwise
KEEP_RECENT = 6  # newest messages always sent in full
CHARS_PER_TOKEN = 3  # rough; Lao and Thai often need more tokens per character than English

TITLE_PROMPT = (
    "Write a title of at most 6 words for this conversation, in the same language as the "
    "user's message. Reply with the title only: no quotes, no punctuation at the end."
)
SUMMARY_PROMPT = (
    "Summarize the conversation below so the summary can replace it. Keep facts, names, "
    "numbers, decisions, the user's preferences and open questions. Write in the same "
    "language as the conversation, at most 250 words. Reply with the summary only."
)
SUMMARY_LABEL = "Summary of the earlier conversation:"


def clean_title(text: str) -> str:
    line = next((ln for ln in text.splitlines() if ln.strip()), "")
    line = re.sub(r"^(title|ชื่อ|ຫົວຂໍ້)\s*[:：]\s*", "", line.strip(), flags=re.IGNORECASE)
    line = line.strip(" \t\"'`*#“”‘’「」").rstrip(".。")
    return line[:TITLE_MAX].strip()


async def make_title(provider: Provider, model: str, question: str, answer: str) -> str | None:
    messages = [
        {"role": "system", "content": TITLE_PROMPT},
        {"role": "user", "content": f"User: {question[:2000]}\n\nAssistant: {answer[:2000]}"},
    ]
    try:
        title = clean_title(await provider.complete(model, messages, TITLE_TOKENS, think="off"))
    except AppError as e:
        log.info("No title from %s: %s", provider.name, e.code)
        return None
    return title or None


def summary_applies(chat: Chat, path: list[Message]) -> bool:
    return bool(chat.summary and chat.summary_upto_id and any(m.id == chat.summary_upto_id for m in path))


def history_with_summary(chat: Chat, path: list[Message]) -> list[Message]:
    """The part of the path still sent in full: after the summarized messages, if any."""
    if not summary_applies(chat, path):
        return path
    ids = [m.id for m in path]
    return path[ids.index(chat.summary_upto_id) + 1 :]


def add_summary(chat: Chat, history: list[dict], path: list[Message]) -> list[dict]:
    """Put the summary in the (single) system message, like the corrections."""
    if not summary_applies(chat, path):
        return history
    text = f"{SUMMARY_LABEL}\n{chat.summary}"
    if history and history[0]["role"] == "system":
        return [{"role": "system", "content": f"{history[0]['content']}\n\n{text}"}, *history[1:]]
    return [{"role": "system", "content": text}, *history]


async def context_limit(provider: Provider, model: str, params: ChatParams) -> int | None:
    """The chat's context window, when it is known."""
    if provider.capabilities().context_per_request:
        return params.num_ctx  # Ollama: only when the chat sets one
    try:
        for m in await provider.list_models():
            if m.name == model:
                return m.context_length
    except AppError:
        return None
    return None


def estimate_tokens(path: list[Message]) -> int:
    """Tokens the next request will use: the provider's count for the last reply, plus a rough
    count for anything after it; a rough count for everything if no reply has numbers."""
    for i in range(len(path) - 1, -1, -1):
        m = path[i]
        if m.role == "assistant" and m.prompt_tokens:
            after = sum(len(x.content) for x in path[i + 1 :])
            return m.prompt_tokens + (m.completion_tokens or 0) + after // CHARS_PER_TOKEN
    return sum(len(m.content) for m in path) // CHARS_PER_TOKEN


def fold_point(path: list[Message]) -> Message | None:
    """The last message to fold into the summary, keeping the newest KEEP_RECENT in full."""
    if len(path) <= KEEP_RECENT + 1:
        return None
    return path[-KEEP_RECENT - 1]


async def make_summary(
    provider: Provider, model: str, chat: Chat, path: list[Message], upto: Message, limit: int | None
) -> str | None:
    """Fold everything up to `upto` (and any earlier summary) into a new summary."""
    ids = [m.id for m in path]
    start = ids.index(chat.summary_upto_id) + 1 if summary_applies(chat, path) else 0
    folded = path[start : ids.index(upto.id) + 1]
    lines = [f"{SUMMARY_LABEL}\n{chat.summary}"] if start else []
    lines += [f"{m.role.capitalize()}: {m.content}" for m in folded if m.role in ("user", "assistant") and m.content]
    text = "\n\n".join(lines)
    # Keep the request itself well inside the window: about half of it, newest text kept.
    budget = (limit or 8192) * CHARS_PER_TOKEN // 2
    text = text[-budget:]
    messages = [{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": text}]
    try:
        summary = await provider.complete(model, messages, SUMMARY_TOKENS, think="off")
    except AppError as e:
        log.info("No summary from %s: %s", provider.name, e.code)
        return None
    return summary or None


def save_summary(session: Session, chat_id: str, summary: str, upto_id: str) -> None:
    chat = session.get(Chat, chat_id)
    if chat:
        chat.summary, chat.summary_upto_id = summary, upto_id
        session.add(chat)
        session.commit()
