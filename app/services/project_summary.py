"""'Summarize the project': one short overview of all its chats, written by a model on this PC.

Each chat gives its title, its saved summary (when it has one) and the newest part of its
conversation; the newest chats come first and the whole text is kept inside the model's window.
"""

import logging

from sqlmodel import Session, col, select

from ..errors import AppError
from ..models import Chat, ChatFolder
from ..providers import PROVIDERS, get_provider
from . import chat_tree

log = logging.getLogger(__name__)

MAX_CHATS = 30
CHAT_CHARS = 2_500  # the newest text of one chat
TOTAL_CHARS = 24_000  # about 6k tokens: fits small models' windows with room for the answer
SUMMARY_TOKENS = 700
LANGUAGES = {"en": "English", "lo": "Lao", "th": "Thai"}

PROMPT = (
    "You write the overview of a project from its chats. Write in {language}, in Markdown, "
    "with exactly these three headings: {done}, {decided}, {todo}. Under each, a few short "
    "bullet points: what was done, what was decided, and what is still open or to do. Keep "
    "names, numbers and dates. Do not invent anything that is not in the chats. Reply with "
    "the overview only."
)
HEADINGS = {
    "en": ("Done", "Decided", "Still to do"),
    "lo": ("ເຮັດແລ້ວ", "ຕັດສິນໃຈແລ້ວ", "ຍັງຕ້ອງເຮັດ"),
    "th": ("ทำแล้ว", "ตัดสินใจแล้ว", "ยังต้องทำ"),
}


def project_chats(session: Session, folder_id: str) -> list[Chat]:
    """Its listed chats, newest first (temporary chats are never kept, so they are left out)."""
    rows = session.exec(
        select(Chat)
        .where(Chat.folder_id == folder_id, Chat.kind == "chat", col(Chat.temporary).is_(False))
        .order_by(col(Chat.updated_at).desc())
        .limit(MAX_CHATS)
    )
    return list(rows)


def chat_text(session: Session, chat: Chat) -> str:
    parts = [f"## {chat.title or 'Untitled chat'}"]
    if chat.summary:
        parts.append(chat.summary)
    if chat.active_leaf_id:
        path = chat_tree.path_to(session, chat.active_leaf_id)
        said = "\n".join(f"{m.role}: {m.content}" for m in path if m.role in ("user", "assistant") and m.content)
        parts.append(said[-CHAT_CHARS:])
    return "\n".join(parts)


def pick_model(session: Session, folder: ChatFolder, chats: list[Chat], defaults: dict) -> tuple[str, str]:
    """The project's own model for new chats, else the one its newest chat uses."""
    if defaults.get("provider") in PROVIDERS and defaults.get("model"):
        return defaults["provider"], defaults["model"]
    for c in chats:
        if c.provider in PROVIDERS and c.model:
            return c.provider, c.model
    raise AppError("PROJECT_NO_MODEL", 400, project=folder.name)


async def summarize(session: Session, folder: ChatFolder, defaults: dict, lang: str) -> str:
    chats = project_chats(session, folder.id)
    if not chats:
        raise AppError("PROJECT_NO_CHATS", 400, project=folder.name)
    provider_name, model = pick_model(session, folder, chats, defaults)
    text, used = "", 0
    for c in chats:
        part = chat_text(session, c)
        if used + len(part) > TOTAL_CHARS:
            break
        text, used = f"{text}\n\n{part}" if text else part, used + len(part)
    done, decided, todo = HEADINGS.get(lang, HEADINGS["en"])
    system = PROMPT.format(language=LANGUAGES.get(lang, "English"), done=done, decided=decided, todo=todo)
    if folder.instructions:
        system += f"\n\nWhat the project is for: {folder.instructions}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    summary = await get_provider(provider_name, session).complete(model, messages, SUMMARY_TOKENS, think="off")
    if not summary.strip():
        raise AppError("PROJECT_SUMMARY_EMPTY", 502, model=model)
    return summary.strip()
