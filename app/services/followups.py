"""Follow-up questions under an answer (PHASE12.md item 93; setting chat.followups).

After an answer the chat's model writes three short questions the user may want to ask next,
in the user's language. Thinking is asked off (they are short), and a failure means no chips,
never an error in the chat.
"""

import logging
import re

from ..errors import AppError
from ..providers.base import Provider, without_thinking

log = logging.getLogger(__name__)

COUNT = 3
MAX_CHARS = 120
TOKENS = 400
PROMPT = (
    "Suggest 3 short follow-up questions the user may want to ask next about this conversation. "
    "Write them in the user's language, as the user would ask them, each at most 15 words. "
    "One question per line, nothing else."
)


def parse(text: str) -> list[str]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    out: list[str] = []
    for line in text.splitlines():
        q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip("\"'`“”*").strip()
        if 3 <= len(q) <= MAX_CHARS and q.lower() not in (o.lower() for o in out):
            out.append(q)
        if len(out) == COUNT:
            break
    return out


async def make(provider: Provider, model: str, question: str, answer: str) -> list[str]:
    messages = without_thinking(
        [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": f"User: {question[:1500]}\n\nAssistant: {answer[:2500]}"},
        ]
    )
    try:
        return parse(await provider.complete(model, messages, TOKENS, think="off"))
    except AppError as e:
        log.info("No follow-up questions from %s: %s", provider.name, e.code)
        return []
