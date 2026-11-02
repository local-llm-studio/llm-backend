"""Chats and messages: create, read, update, send (SSE), regenerate (SSE) and stop."""

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlmodel import Session, col, select
from starlette.background import BackgroundTask

from ..agent import admin as agent_admin
from ..agent import config as agent_config
from ..agent import loop as agent_loop
from ..agent import policy as agent_policy
from ..agent import tools as agent_tools
from ..db import get_engine
from ..errors import AppError
from ..models import AIProfile, Chat, ChatFolder, Message, now
from ..providers import PROVIDERS, get_provider
from ..providers.base import ChatParams
from ..rag import prompt as rag_prompt
from ..rag import whole as rag_whole
from ..remote_guard import is_remote
from ..services import answer_style, chat_tree, chatlogs, corrections, prompt_budget, reply_language, summaries
from ..services import attachments as attachment_service
from ..services import followups as followups_service
from ..services import memory as memory_service
from ..services import search as search_service
from ..services import skills as skills_service
from ..services import streaming as streaming_service
from ..services import think as think_service
from ..services import web as web_service
from ..services.streaming import request_stop, sse, stream_reply
from ..translate import service as translate_service
from . import attachments as attachments_router
from . import folders as folders_router
from . import memories as memories_router
from . import settings as settings_router
from . import skills as skills_router
from .deps import SessionDep

log = logging.getLogger(__name__)
router = APIRouter()
MY_AI_MAX_TOKENS = 1024  # answer length for chats with a My AI that set none

TITLE_LENGTH = 40
# What a chat gets from its AI (My AI) and cannot change while the AI is set
LOCKED_BY_AI = {
    "system_prompt",
    "provider",
    "model",
    "params",
    "use_knowledge",
    "use_memory",
    "agent_mode",
    "pivot_lang",
}


class ChatPatch(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    system_prompt: str | None = None
    provider: str | None = None
    model: str | None = None
    params: dict[str, Any] | None = None
    pinned: bool | None = None
    use_corrections: bool | None = None
    use_knowledge: bool | None = None
    use_web: bool | None = None
    agent_mode: bool | None = None
    agent_auto: bool | None = None  # Auto mode (threat model T-15), kept with the chat's grants
    use_memory: bool | None = None
    use_notes: bool | None = None  # a project chat reads the project's notes
    pivot_lang: Literal["", "en", "th"] | None = None
    active_leaf_id: str | None = None
    ai_id: str | None = None  # My AI: use this AI (its latest version); null = back to a plain chat
    folder_id: str | None = None  # chat list folder; null = not in a folder
    keep: bool | None = None  # a temporary chat becomes a normal one (never back)


class NewMessage(BaseModel):
    content: str = Field(min_length=1)
    parent_id: str | None = None  # default: the chat's active leaf
    attachment_ids: list[str] = Field(default_factory=list, max_length=10)  # files from the composer
    source: Literal["text", "voice"] = "text"  # voice turns are treated more strictly in Agent mode
    research: bool = False  # deep research (needs "Search the web" on)


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rules = {"temperature": (float, 0.0, 2.0), "max_tokens": (int, 1, 1_000_000), "num_ctx": (int, 256, 10_000_000)}
    for key, value in params.items():
        if key == "think":  # "off", "auto" (the app decides per question), or none / "on"
            if value not in (None, "on", "auto", "off"):
                raise AppError("INVALID_PARAM", key=key)
            if value in ("auto", "off"):
                out[key] = value
            continue
        if key not in rules:
            raise AppError("INVALID_PARAM", key=key)
        if value is None:
            continue
        kind, lo, hi = rules[key]
        try:
            value = kind(value)
        except (TypeError, ValueError) as e:
            raise AppError("INVALID_PARAM", key=key) from e
        if not lo <= value <= hi:
            raise AppError("INVALID_PARAM", key=key)
        out[key] = value
    return out


class TagsBody(BaseModel):
    names: list[str] = Field(max_length=50)


def chat_detail(session: Session, chat: Chat) -> dict:
    path = chat_tree.path_to(session, chat.active_leaf_id)
    tags = chat_tree.tags_by_chat(session, [chat.id]).get(chat.id, [])
    parent = session.get(Chat, chat.parent_chat_id) if chat.parent_chat_id else None
    return {
        **chat_tree.chat_dict(chat, tags),
        "parent_chat_title": parent.title if parent else None,
        "messages": [chat_tree.message_dict(m, session) for m in path],
    }


@router.get("/api/chats")
def list_chats(session: SessionDep) -> list[dict]:
    # Compare runs have their own page.
    query = select(Chat).where(Chat.kind == "chat", col(Chat.temporary).is_(False))
    chats = list(session.exec(query))
    tags = chat_tree.tags_by_chat(session)
    # by the newest message: settings changed or a voice chat made ready without a word said
    # do not move a chat up the list (updated_at changes for those too)
    last = dict(session.exec(select(Message.chat_id, func.max(Message.created_at)).group_by(Message.chat_id)).all())
    out = []
    for c in chats:
        item = chat_tree.chat_dict(c, tags.get(c.id))
        item["last_message_at"] = (last.get(c.id) or c.created_at).isoformat()
        out.append(item)
    return sorted(out, key=lambda i: (i["pinned"], i["last_message_at"]), reverse=True)


@router.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, request: Request, session: SessionDep) -> dict:
    chat = chat_tree.get_chat(session, chat_id)
    # Messages, tags links and tool calls go with it (ON DELETE CASCADE).
    chat.active_leaf_id = None
    session.add(chat)
    session.flush()
    session.delete(chat)
    chat_tree.prune_unused_tags(session)
    session.commit()
    # The chat_logs copies go too, even when saving to files is switched off.
    chatlogs.remove(_logs(request), chat_id)
    return {"deleted": chat_id}


@router.get("/api/search")
def search(q: str, session: SessionDep) -> list[dict]:
    return search_service.search(session, q[:200])


@router.get("/api/search/notes")
def search_notes(q: str, session: SessionDep) -> list[dict]:
    """The chat list's search also finds projects' notes."""
    return search_service.search_notes(session, q[:200])


@router.get("/api/tags")
def list_tags(session: SessionDep) -> list[str]:
    return sorted({n for names in chat_tree.tags_by_chat(session).values() for n in names})


@router.put("/api/chats/{chat_id}/tags")
def put_tags(chat_id: str, body: TagsBody, session: SessionDep) -> dict:
    chat = chat_tree.get_chat(session, chat_id)
    if any(len(n) > 40 for n in body.names):
        raise AppError("INVALID_TAG")
    chat_tree.set_tags(session, chat, body.names)
    session.commit()
    return chat_detail(session, chat)


class NewChat(BaseModel):
    temporary: bool = False  # a chat that leaves no trace


def delete_temporary(session, keep: str | None = None) -> int:
    """Delete temporary chats (all, or all but `keep`). Returns how many."""
    gone = 0
    for c in session.exec(select(Chat).where(col(Chat.temporary).is_(True))):
        if c.id != keep:
            c.active_leaf_id = None
            session.add(c)
            session.flush()
            session.delete(c)
            gone += 1
    session.commit()
    return gone


@router.post("/api/chats")
def create_chat(session: SessionDep, body: NewChat | None = None) -> dict:
    """New chats inherit the last system prompt, provider and model used."""
    s = settings_router.read_all(session)
    temporary = bool(body and body.temporary)
    if temporary:
        delete_temporary(session)  # one temporary chat at a time
    chat = Chat(
        temporary=temporary,
        system_prompt=s["chat.last_system_prompt"],
        provider=s["chat.last_provider"] or "ollama",
        model=s["chat.last_model"] or None,
        use_web=bool(s["chat.web_search"]),
        use_memory=bool(s["chat.use_memory"]),
        params_json="{}" if s["chat.think_mode"] == "on" else json.dumps({"think": s["chat.think_mode"]}),
    )
    session.add(chat)
    session.commit()
    session.refresh(chat)
    return chat_detail(session, chat)


@router.get("/api/chats/{chat_id}")
def get_chat(chat_id: str, session: SessionDep) -> dict:
    return chat_detail(session, chat_tree.get_chat(session, chat_id))


def _only_think(chat: Chat, params: dict | None) -> bool:
    """New params that differ from the chat's only in "think" (the bar's Think button): allowed in a
    chat with a My AI, whose other settings come from the AI."""
    old = {k: v for k, v in json.loads(chat.params_json or "{}").items() if k != "think"}
    return {k: v for k, v in (params or {}).items() if k != "think"} == old


@router.patch("/api/chats/{chat_id}")
def update_chat(chat_id: str, patch: ChatPatch, request: Request, session: SessionDep) -> dict:
    chat = chat_tree.get_chat(session, chat_id)
    changes = patch.model_dump(exclude_unset=True)
    if "ai_id" in changes:
        ai_id = changes.pop("ai_id")
        if ai_id:
            from ..services import myai as myai_service

            profile = session.get(AIProfile, ai_id)
            if profile is None:
                raise AppError("AI_NOT_FOUND", 404, ai_id=ai_id)
            if changes.keys() & LOCKED_BY_AI:
                raise AppError("AI_LOCKED", 409)
            agent_was_on = chat.agent_mode
            myai_service.apply_to_chat(session, chat, profile)
            if agent_was_on and not chat.agent_mode:
                agent_loop.stop_all(request.app.state.approvals, chat.id)
                chat.agent_grants_json = None
        else:
            chat.ai_id = chat.ai_version_id = None
    elif chat.ai_id and any(
        k in LOCKED_BY_AI and not (k == "agent_mode" and v is False) and not (k == "params" and _only_think(chat, v))
        for k, v in changes.items()
    ):
        # The AI's settings are edited in My AI (a new version), not per chat. Turning Agent
        # mode off is always allowed.
        raise AppError("AI_LOCKED", 409)
    if "provider" in changes and changes["provider"] not in PROVIDERS:
        raise AppError("UNKNOWN_PROVIDER", provider=changes["provider"] or "")
    if "params" in changes:
        chat.params_json = json.dumps(_clean_params(changes.pop("params") or {}))
    if changes.get("active_leaf_id"):
        leaf = chat_tree.get_message(session, changes["active_leaf_id"])
        if leaf.chat_id != chat.id:
            raise AppError("MESSAGE_NOT_FOUND", 404, message_id=leaf.id)
    if changes.get("folder_id"):
        from .folders import get_folder

        get_folder(session, changes["folder_id"])  # FOLDER_NOT_FOUND
    if "title" in changes:
        chat.title_auto = False  # a name the user gave is never replaced
    if changes.pop("keep", None):
        chat.temporary = False
    if is_remote(request) and (changes.get("agent_mode") or changes.get("agent_auto")):
        raise AppError("REMOTE_PC_ONLY", 403)  # T-21: Agent mode is switched on at the PC only
    if changes.get("agent_mode"):
        blocked = agent_policy.gate(agent_config.read(session), True, agent_admin.is_elevated())
        if blocked:
            raise AppError(blocked, 403)
    elif changes.get("agent_mode") is False:
        # Turning it off also cancels waiting approvals and stops a running turn.
        agent_loop.stop_all(request.app.state.approvals, chat.id)
        chat.agent_grants_json = None
    if "agent_auto" in changes:
        auto = bool(changes.pop("agent_auto"))
        if auto and not changes.get("agent_mode", chat.agent_mode):
            raise AppError("AGENT_DISABLED", 409)
        grants = agent_policy.Grants.from_json(chat.agent_grants_json)
        grants.auto = auto
        chat.agent_grants_json = grants.to_json()
    for key, value in changes.items():
        setattr(chat, key, value)
    chat.updated_at = now()
    session.add(chat)
    session.commit()
    # Remember the last choices so the next new chat starts with them.
    remembered = {
        f"chat.last_{k}": changes[k] for k in ("system_prompt", "provider", "model") if changes.get(k) is not None
    }
    if remembered:
        settings_router.write(session, remembered, request.app.state.cfg.host_allowlist)
    session.refresh(chat)
    _sync_files(request, chat.id)
    return chat_detail(session, chat)


def _logs(request: Request):
    return request.app.state.cfg.chat_logs_dir


def _sync_files(request: Request, chat_id: str) -> None:
    chatlogs.sync(get_engine(), _logs(request), chat_id)


def _snapshot(m: Message) -> SimpleNamespace:
    keys = ("id", "role", "content", "status", "prompt_tokens", "completion_tokens")
    snap = SimpleNamespace(**{k: getattr(m, k) for k in keys})
    # Pivot translation: the model saw (and wrote) the pivot-language text, so it gets that back.
    if m.pivot_json:
        pj = json.loads(m.pivot_json)
        snap.content = pj.get("pivot") or pj.get("original") or snap.content
    return snap


async def _summary_needed(provider, model, params, chat, path, at: float) -> tuple[Message, int] | None:
    """The message to fold up to and the context size, when the next request would fill `at` of it."""
    upto = summaries.fold_point(path)
    if upto is None or upto.id == chat.summary_upto_id:
        return None
    limit = await summaries.context_limit(provider, model, params)
    if not limit or summaries.estimate_tokens(path) < limit * at:
        return None
    return upto, limit


async def _research(provider, model, question: str, reply_id: str, sources: dict, state: dict, pages: int):
    """Run the deep research, yielding its progress as SSE events; the pages go into `sources`."""
    stop = asyncio.Event()
    streaming_service._stops[reply_id] = stop  # Stop works before the answer starts streaming
    queue: asyncio.Queue[str] = asyncio.Queue()

    async def progress(step: str, **data) -> None:
        await queue.put(sse("researching", {"step": step, **data}))

    task = asyncio.ensure_future(
        web_service.research(provider, model, question, len(sources["items"]) + 1, progress, stop.is_set, pages)
    )
    sources["research"] = True
    try:
        while not task.done() or not queue.empty():
            getter = asyncio.ensure_future(queue.get())
            done, _ = await asyncio.wait({task, getter}, return_when=asyncio.FIRST_COMPLETED)
            if getter in done:
                yield getter.result()
            else:
                getter.cancel()
        try:
            sources["items"] = [*sources["items"], *task.result()]
        except web_service.Stopped:
            state["stopped"] = True
        except AppError as e:
            sources["web_error"] = e.code
    finally:
        task.cancel()
        streaming_service._stops.pop(reply_id, None)


def _project(session, chat: Chat) -> ChatFolder | None:
    """The chat's folder when it acts as a project (instructions, chosen documents or
    a folder on this PC)."""
    if chat.kind != "chat" or not chat.folder_id:
        return None
    folder = session.get(ChatFolder, chat.folder_id)
    if folder is None or (
        not folder.instructions
        and folder.document_ids_json is None
        and not folder.root_path
        and not folder.links_json
        and not folder.role
    ):
        return None
    return folder


def _with_project(session, system_prompt: str, project: ChatFolder | None) -> str:
    """The project's instructions and role, and its linked projects: their roles (work to leave to
    them) and what was done there (their summaries)."""
    if project is None:
        return system_prompt
    blocks = [f'Instructions of the project "{project.name}":\n{project.instructions}'] if project.instructions else []
    others = folders_router.linked(session, project)
    if project.role:
        blocks.append(f"This project's part of the work: {project.role}. Keep to this part.")
    for other in others:
        lines = [f'Linked project "{other.name}"']
        if other.role:
            lines.append(
                f"Its part of the work: {other.role}. Work that belongs to that part is done in that project: "
                "say so and leave it to it instead of doing it here."
            )
        about = (other.summary or other.instructions or "").strip()[: folders_router.SUMMARY_CHARS]
        if about:
            lines.append(f"What was done there:\n{about}")
        if len(lines) > 1:
            blocks.append("\n".join(lines))
    if not blocks:
        return system_prompt
    block = "\n\n".join(blocks)
    return f"{system_prompt}\n\n{block}" if system_prompt else block


def _with_notes(session, chat: Chat, system_prompt: str) -> str:
    """A project chat with "Use notes" on: the notes the user wrote in the project."""
    if not (chat.kind == "chat" and chat.folder_id and chat.use_notes and not chat.temporary):
        return system_prompt
    text = folders_router.notes_text(session, chat.folder_id)
    if not text:
        return system_prompt
    block = f"Notes the user wrote in this project (their own notes, use them as information):\n\n{text}"
    return f"{system_prompt}\n\n{block}" if system_prompt else block


async def _find_sources(engine, indexer, question: str, k: int, documents: list[str] | None = None) -> dict:
    """Excerpts for "Use my documents". Any problem is reported, never stops the reply."""
    from ..rag import deps

    if deps.missing():
        return {"items": [], "error": "RAG_EXTRA_MISSING"}
    try:
        with Session(engine) as s:
            items = await indexer.search(s, question, k, documents)
    except AppError as e:
        return {"items": [], "error": e.code}
    return {"items": items, "error": None}


async def _auto_title(engine, provider, model, chat_id, reply_id, question) -> str | None:
    """Name a new chat after its first finished reply, unless the user renamed it meanwhile."""
    with Session(engine) as s:
        reply = s.get(Message, reply_id)
        if reply is None or reply.status != "complete" or not reply.content:
            return None
        answer = reply.content
    title = await summaries.make_title(provider, model, question, answer)
    if not title:
        return None
    with Session(engine) as s:
        chat = s.get(Chat, chat_id)
        if chat is None or not chat.title_auto:
            return None
        chat.title = title
        s.add(chat)
        s.commit()
    return title


async def _agent_state(session: Session, chat: Chat, provider, model: str) -> dict:
    """Whether this chat's next reply can use tools, and if not, why (for the toggle and the reply)."""
    cfg = agent_config.read(session)
    reason = agent_policy.gate(cfg, True, agent_admin.is_elevated())
    if reason is None and chat.kind != "chat":
        reason = "AGENT_DISABLED"
    if reason is None:
        try:
            if not await provider.supports_tools(model):
                reason = "TOOL_CALLING_UNSUPPORTED"
        except AppError as e:
            reason = e.code
    return {"available": reason is None, "reason": reason, "enabled": cfg.enabled}


def _builtin(request: Request, session: Session, chat: Chat):
    """The built-in engine's provider when this chat uses a My AI and Settings › My AI chooses the
    engine in the app, else None."""
    from ..services import myai as myai_service

    return myai_service.builtin_provider(session, request.app.state.llama, chat)


def _chat_provider(request: Request, session: Session, chat: Chat, name: str | None):
    """The provider that answers in this chat: the built-in engine for a My AI that uses it."""
    builtin = _builtin(request, session, chat) if name in (None, "llamacpp") else None
    if builtin is not None:
        return builtin
    if name not in PROVIDERS:
        raise AppError("NO_MODEL_SELECTED")
    return get_provider(name, session)


@router.get("/api/chats/{chat_id}/agent")
async def agent_state(chat_id: str, request: Request, session: SessionDep) -> dict:
    chat = chat_tree.get_chat(session, chat_id)
    builtin = _builtin(request, session, chat)
    if builtin is not None:
        return await _agent_state(session, chat, builtin, builtin.alias)
    if not chat.provider or not chat.model:
        cfg = agent_config.read(session)
        return {"available": False, "reason": "NO_MODEL_SELECTED", "enabled": cfg.enabled}
    return await _agent_state(session, chat, get_provider(chat.provider, session), chat.model)


def _save_pivot(engine, message_id: str, data: dict) -> None:
    with Session(engine) as s:
        msg = s.get(Message, message_id)
        if msg:
            msg.pivot_json = json.dumps(data, ensure_ascii=False)
            s.add(msg)
            s.commit()


async def _translate_back(engine, translator, reply_id: str, lang: str) -> dict:
    """Translate the finished answer to Lao; keep the model's own text as `original`."""
    with Session(engine) as s:
        msg = s.get(Message, reply_id)
        original = msg.content if msg else ""
    if not original.strip():
        return {"message_id": reply_id, "error": None}
    try:
        lao = await asyncio.to_thread(translator.translate, original, "lo")
    except AppError as e:
        return {"message_id": reply_id, "error": e.code}  # the answer stays in the pivot language
    with Session(engine) as s:
        msg = s.get(Message, reply_id)
        if msg:
            msg.content = lao
            msg.pivot_json = json.dumps({"lang": lang, "original": original}, ensure_ascii=False)
            s.add(msg)
            s.commit()
    return {"message_id": reply_id, "error": None}


def _save_prompt_parts(engine, reply_id: str, info: dict, start: dict) -> None:
    """What the prompt was made of, kept with the answer (and sent with "start")."""
    with Session(engine) as s:
        msg = s.get(Message, reply_id)
        if msg:
            msg.prompt_parts_json = json.dumps(info)
            s.add(msg)
            s.commit()
    start["assistant_message"]["prompt_parts"] = info


def _take_proposals(engine, reply_id: str) -> list[str] | None:
    """Move <remember> facts out of the saved answer into memory_proposals (nothing is saved as a
    memory). None when the reply had none."""
    with Session(engine) as s:
        msg = s.get(Message, reply_id)
        if msg is None or "<remember>" not in msg.content.lower():
            return None
        msg.content, proposals = memory_service.extract_proposals(msg.content)
        msg.memory_proposals = json.dumps(proposals, ensure_ascii=False) if proposals else None
        s.add(msg)
        s.commit()
        return proposals


def _start_reply(
    request: Request,
    session: Session,
    chat: Chat,
    parent: Message,
    target: tuple[str, str] | None = None,
    research: bool = False,
) -> StreamingResponse:
    """Create the assistant message under `parent` and stream the provider's reply into it.

    `target` (provider, model) overrides the chat's own choice; Compare uses it.
    """
    builtin = None
    if target is None:
        from ..services import myai as myai_service

        myai_service.require_trained(session, chat)
        builtin = _builtin(request, session, chat)
    if builtin is not None:
        provider_name, model, provider = builtin.name, builtin.alias, builtin
    else:
        provider_name, model = target or (chat.provider, chat.model)
        if not provider_name or not model:
            raise AppError("NO_MODEL_SELECTED")
        if provider_name == "llamacpp":  # Compare: a My AI file on the built-in engine
            from ..services import myai as myai_service

            provider = myai_service.builtin_by_name(session, request.app.state.llama, model)
        else:
            provider = get_provider(provider_name, session)
    settings = settings_router.read_all(session)
    path = chat_tree.path_to(session, parent.id)
    # Plain copies: the database session is closed while the reply streams.
    snap_path = [_snapshot(m) for m in path]
    # Attachments: document text goes into its message (untrusted, labeled); images only with
    # the newest user message, and only if the model can see them (checked in prepare()).
    files = attachments_router.for_messages(session, [m.id for m in path if m.role == "user"])
    doc_chars: dict[str, int] = {}  # attached document text per message (prompt parts)
    for m in snap_path:
        docs = [(a.filename, a.text or "") for a in files.get(m.id, []) if a.kind == "document"]
        if docs:
            block = attachment_service.documents_block(docs)
            doc_chars[m.id] = len(block) + 2
            m.content = f"{m.content}\n\n{block}"
    images = [
        (a.mime, request.app.state.cfg.data_dir / a.path, a.filename)
        for a in files.get(parent.id, [])
        if a.kind == "image"
    ]
    image_texts = {a.filename: a.text for a in files.get(parent.id, []) if a.kind == "image" and a.text}
    vision = {"ok": False}
    # Lao pivot translation: a Lao question goes to the model in English or Thai, and the answer
    # comes back translated to Lao (both texts are kept).
    pivot = {"lang": chat.pivot_lang if chat.kind == "chat" and translate_service.is_lao(parent.content) else ""}
    project = _project(session, chat)  # the chat's folder as a project
    snap_chat = SimpleNamespace(
        system_prompt=_with_notes(session, chat, _with_project(session, chat.system_prompt, project)),
        summary=chat.summary,
        summary_upto_id=chat.summary_upto_id,
    )
    project_docs = folders_router.project_documents(session, project) if project else None
    # Corrected answers to similar questions go into the system prompt (Review page).
    matches = corrections.find_matches(session, parent.content) if chat.use_corrections else []
    # A chat of one of My AIs gets the most similar reviewed examples of its data
    bank_examples: list[dict] = []
    ai_profile = session.get(AIProfile, chat.ai_id) if chat.ai_id else None
    if ai_profile and ai_profile.example_bank and ai_profile.folder:
        from ..services import example_bank
        from ..services import myai as myai_service

        exclude = myai_service.write_eval_exclude(session, ai_profile)
        bank_examples = example_bank.find(example_bank.bank(Path(ai_profile.folder), exclude), parent.content)
    # Long-term memory (approved facts) and the note that the model may propose new ones.
    want_memory = chat.kind == "chat" and chat.use_memory and not chat.temporary
    facts = memories_router.enabled_facts(session, chat.folder_id) if want_memory else []

    def build_history() -> list[dict]:
        # Each part's size is recorded (shown under the answer), and reference text is
        # cut to what still fits the context when its size is known
        parts = dict.fromkeys(prompt_budget.PARTS, 0)
        recent = summaries.history_with_summary(snap_chat, snap_path)
        history = summaries.add_summary(snap_chat, chat_tree.history_for_model(snap_chat, recent), snap_path)
        parts["system"] = prompt_budget.system_chars(history)
        parts["attachments"] = sum(doc_chars.get(m.id, 0) for m in recent)
        parts["conversation"] = max(0, prompt_budget.message_chars(history) - parts["attachments"])

        def grow(name: str, add) -> None:
            nonlocal history
            before = prompt_budget.system_chars(history)
            history = add(history)
            parts[name] += prompt_budget.system_chars(history) - before

        if want_memory:
            grow("memory", lambda h: memory_service.with_memories(h, facts, propose=settings["memory.propose"]))
        grow("corrections", lambda h: corrections.with_examples(h, matches))
        if bank_examples:
            from ..services import example_bank

            grow("examples", lambda h: example_bank.with_examples(h, bank_examples))
            # which examples this answer was shown (kept with the answer)
            prompt_info["examples"] = [{"question": e["question"][:120], "score": e["score"]} for e in bank_examples]
        style = settings["chat.answer_style"] if is_chat else "plain"
        later = (len(answer_style.RICH) if style == "rich" else 0) + len(skill["body"])
        used = prompt_budget.system_chars(history) + prompt_budget.message_chars(history) + later
        room = prompt_budget.room_for_references(ctx["limit"], used, params.max_tokens)
        refs, cut = prompt_budget.fit(sources["items"], room)
        docs = [i for i in refs if i.get("kind") != "web"]
        grow("documents", lambda h: rag_prompt.with_excerpts(h, docs, whole=bool(sources.get("whole"))))
        grow("web", lambda h: web_service.with_pages(h, refs))
        if is_chat:
            grow("style", lambda h: answer_style.with_style(h, style))
        if skill["name"]:
            grow("skill", lambda h: skills_service.with_skill(h, skill["name"], skill["body"]))
        if research_state["on"] and history and history[0]["role"] == "system":
            report = f"{history[0]['content']}\n\n{web_service.REPORT_INSTRUCTION}"
            grow("web", lambda h: [{"role": "system", "content": report}, *h[1:]])
        if is_chat and not pivot["lang"] and not agent["available"]:
            # a Thai or Lao question is answered in that language (a Lao pivot is translated back;
            # with the agent the rule goes after its instructions, so it stays last)
            grow("style", lambda h: reply_language.with_language(h, question))
        prompt_info.update(parts=parts, trimmed=cut, context=ctx["limit"])
        if images and history and history[-1]["role"] == "user":
            if vision["ok"]:
                pics = [(mime, attachment_service.b64(p)) for mime, p, _ in images if p.is_file()]
                history[-1] = provider.user_message_with_images(history[-1]["content"], pics)
            else:
                # The text read from the images by OCR, when there is some
                read = [(name, image_texts[name]) for _, _, name in images if image_texts.get(name)]
                unread = [name for _, _, name in images if not image_texts.get(name)]
                notes = []
                if read:
                    notes.append(attachment_service.documents_block(read))
                if unread:
                    notes.append(f"[The user attached images ({', '.join(unread)}), but this model cannot see images.]")
                history[-1] = {**history[-1], "content": "\n\n".join([history[-1]["content"], *notes])}
        return history

    is_chat = chat.kind == "chat"
    want_title = (
        is_chat and not chat.temporary and parent.parent_id is None and chat.title_auto and settings["chat.auto_title"]
    )
    want_summary = is_chat  # a long chat is always folded into a summary near the context limit
    want_knowledge = is_chat and chat.use_knowledge
    want_web = is_chat and chat.use_web
    if research and not want_web:
        raise AppError("WEB_SEARCH_OFF", 409)
    research_state = {"on": research, "stopped": False}
    top_k = settings["rag.top_k"]
    sources: dict = {"items": [], "error": None}
    # T-21: a message from a paired phone runs without agent tools (approvals are made at the PC)
    # T-20b: in a project that links a folder, the file tools work there with Agent mode off too
    folder_mode = is_chat and not chat.agent_mode and project is not None and bool(project.root_path)
    want_agent = is_chat and (chat.agent_mode or folder_mode) and not is_remote(request)
    agent: dict = {"available": False, "reason": None}
    # The skills this chat may use (name, description, body) and the one chosen
    skill_rows = [(x.name, x.description, x.body) for x in skills_router.enabled_skills(session)] if is_chat else []
    skill: dict = {"name": None, "body": ""}
    ctx: dict = {"limit": None}  # the context size in tokens, when known (prepare)
    prompt_info: dict = {}
    voice = parent.input_source == "voice"
    reply = Message(
        chat_id=chat.id,
        parent_id=parent.id,
        role="assistant",
        status="streaming",
        provider=provider_name,
        model=model,
        corrections_used=len(matches) or None,
        compare_group_id=chat.id if chat.kind == "compare" else None,
    )
    session.add(reply)
    session.flush()
    chat.active_leaf_id = reply.id
    chat.updated_at = now()
    session.add(chat)
    session.commit()
    session.refresh(reply)
    session.refresh(parent)
    start = {
        "user_message": chat_tree.message_dict(parent, session),
        "assistant_message": chat_tree.message_dict(reply, session),
    }
    params = ChatParams.from_dict(json.loads(chat.params_json or "{}"))
    if chat.ai_id and params.max_tokens is None:
        # a small trained model may not end its turn: a long answer is cut here (the chat's own
        # "max tokens" setting replaces this)
        params.max_tokens = MY_AI_MAX_TOKENS
    if not provider.capabilities().context_per_request:
        params.num_ctx = None
    # Think "auto" decides for this question (no extra model call)
    params.think = think_service.resolve(params.think, parent.content, voice)
    chat_id, reply_id, question, parent_id = chat.id, reply.id, parent.content, parent.id
    engine = get_engine()

    async def prepare():
        """Before the reply: summarize a long chat, find document excerpts."""
        try:
            ctx["limit"] = await summaries.context_limit(provider, model, params)
        except Exception:  # noqa: BLE001 - unknown: nothing is cut
            ctx["limit"] = None
        if skill_rows:
            # `/name` picks a skill directly; otherwise the chat's own model chooses (or none)
            chosen = skills_service.forced(question, {n for n, _, _ in skill_rows})
            if chosen is None and settings["skills.auto"]:
                chosen = await skills_service.choose(provider, model, question, [(n, d) for n, d, _ in skill_rows])
            if chosen:
                skill.update(name=chosen, body=next(b for n, _, b in skill_rows if n == chosen))
                with Session(engine) as s:
                    msg = s.get(Message, reply_id)
                    if msg:
                        msg.skills_json = json.dumps([chosen])
                        s.add(msg)
                        s.commit()
                start["assistant_message"]["skills"] = [chosen]
        if want_summary:
            # normally made after the previous answer (_summarize_after); here only when this
            # request would not fit otherwise
            fold = await _summary_needed(provider, model, params, snap_chat, snap_path, summaries.SUMMARY_BEFORE)
            if fold is not None:
                upto, limit = fold
                yield sse("summarizing", {})
                text = await summaries.make_summary(provider, model, snap_chat, snap_path, upto, limit)
                if text:
                    with Session(engine) as s:
                        summaries.save_summary(s, chat_id, text, upto.id)
                    snap_chat.summary, snap_chat.summary_upto_id = text, upto.id
        if want_knowledge:
            docs = project_docs
            # a project's own documents go in full while they fit, else excerpts are searched
            whole = None
            if docs:
                with Session(engine) as s:
                    whole = await rag_whole.whole_documents(s, docs, rag_whole.budget(ctx["limit"] or params.num_ctx))
            if whole:
                sources.update(items=whole, error=None, whole=True)
            else:
                sources.update(await _find_sources(engine, request.app.state.indexer, question, top_k, docs))
        if want_web and research_state["on"]:
            # Planned searches and notes from every page read; Stop works between steps
            research = _research(
                provider, model, question, reply_id, sources, research_state, settings["web.research_pages"]
            )
            async for event in research:
                yield event
        elif want_web:
            # The model decides whether to search; only the search text leaves
            # the PC, and the pages are untrusted
            yield sse("searching_web", {})
            query = await web_service.make_query(provider, model, question)
            if query is None:
                yield sse("searching_web", {"skipped": True})  # nothing was sent
            else:
                yield sse("searching_web", {"query": query})
                sources["web_query"] = query
                try:
                    pages = await web_service.search_pages(query, len(sources["items"]) + 1, settings["web.pages"])
                    sources["items"] = [*sources["items"], *pages]
                except AppError as e:
                    sources["web_error"] = e.code
        if want_knowledge or want_web:
            with Session(engine) as s:
                msg = s.get(Message, reply_id)
                if msg:
                    msg.sources_json = json.dumps(sources, ensure_ascii=False)
                    s.add(msg)
                    s.commit()
            start["assistant_message"]["sources"] = sources
        if pivot["lang"]:
            yield sse("translating", {"step": "question", "lang": pivot["lang"]})
            try:
                text = await asyncio.to_thread(request.app.state.translator.translate, question, pivot["lang"])
            except AppError as e:
                pivot.update(lang="", error=e.code)  # answer directly; say why
                start["pivot"] = {"error": e.code}
            else:
                _save_pivot(engine, parent_id, {"lang": pivot["lang"], "pivot": text})
                snap_path[-1].content = text
                start["pivot"] = {"lang": pivot["lang"], "question": text}
        if images:
            try:
                vision["ok"] = await provider.supports_vision(model)
            except AppError:
                vision["ok"] = False
            start["vision"] = vision["ok"]
        if want_agent:
            with Session(engine) as s:
                c = s.get(Chat, chat_id)
                if c is not None:
                    agent.update(await _agent_state(s, c, provider, model))
            start["agent"] = agent

    async def gen():
        try:
            async for event in prepare():
                yield event
        except asyncio.CancelledError:
            # Closed before the reply started: do not leave the row "streaming".
            with Session(engine) as s:
                msg = s.get(Message, reply_id)
                if msg:
                    msg.status = "stopped"
                    s.add(msg)
                    s.commit()
            raise
        if research_state["stopped"]:
            # Stop during the research: no answer is written
            with Session(engine) as s:
                msg = s.get(Message, reply_id)
                if msg:
                    msg.status = "stopped"
                    s.add(msg)
                    s.commit()
                    yield sse("done", {"message": chat_tree.message_dict(msg, s)})
            return
        project_roots: list[str] = []
        if agent["available"]:
            with Session(engine) as s:
                cfg = agent_config.read(s)
                if project is not None and project.root_path:
                    # T-20: checked again now (it may be gone, or protected since); unusable: left out
                    try:
                        project_roots = [folders_router.check_project_root(request, s, project.root_path)]
                    except AppError:
                        project_roots = []
        if agent["available"] and (project_roots or not folder_mode):
            if folder_mode:
                cfg = agent_loop.folder_only(cfg, project_roots[0])
                tools = {k: v for k, v in agent_tools.available(cfg).items() if k in agent_loop.FOLDER_TOOLS}
            else:
                cfg = agent_loop.with_roots(cfg, project_roots)
                tools = agent_tools.available(cfg)
            run = agent_loop.AgentRun(
                engine=engine,
                provider=provider,
                model=model,
                params=params,
                chat_id=chat_id,
                reply_id=reply_id,
                tools=tools,
                approvals=request.app.state.approvals,
                protected=request.app.state.agent_protected,
                voice=voice,
                # Document excerpts and attached files are untrusted content too.
                tainted=bool(sources["items"]) or bool(files.get(parent.id)),
                snapshot_dir=request.app.state.cfg.data_dir / "agent" / "snapshots",
                client_exec=request.app.state.client_exec,
                extra_roots=project_roots,
                folder_mode=folder_mode,
            )
            project_folder = project_roots[0] if project_roots else None
            built = build_history()
            history = agent_loop.with_instruction(built, cfg, project_folder)
            prompt_info["parts"]["agent"] = prompt_budget.system_chars(history) - prompt_budget.system_chars(built)
            if not pivot["lang"]:
                with_rule = reply_language.with_language(history, question)
                added = prompt_budget.system_chars(with_rule) - prompt_budget.system_chars(history)
                prompt_info["parts"]["style"] += added
                history = with_rule
            _save_prompt_parts(engine, reply_id, prompt_info, start)
            replies = agent_loop.agent_reply(run, history, start, on_finish=lambda: _sync_files(request, chat_id))
        else:
            history = build_history()
            _save_prompt_parts(engine, reply_id, prompt_info, start)
            replies = stream_reply(
                engine,
                provider,
                model,
                history,
                params,
                reply_id,
                start,
                on_finish=lambda: _sync_files(request, chat_id),
            )
        async for chunk in replies:
            yield chunk
        if want_memory:
            proposals = _take_proposals(engine, reply_id)
            if proposals is not None:
                _sync_files(request, chat_id)
                yield sse("memory", {"message_id": reply_id, "proposals": proposals})
        if pivot["lang"]:
            yield sse("translating", {"step": "answer", "lang": pivot["lang"]})
            back = await _translate_back(engine, request.app.state.translator, reply_id, pivot["lang"])
            _sync_files(request, chat_id)
            yield sse("translated", back)
        if want_title:
            title = await _auto_title(engine, provider, model, chat_id, reply_id, question)
            if title:
                _sync_files(request, chat_id)
                yield sse("title", {"title": title})

    # runs once the stream has ended: the user reads the answer meanwhile
    after = (
        BackgroundTask(_summarize_after, request, engine, provider, model, params, chat_id) if want_summary else None
    )
    return StreamingResponse(
        gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}, background=after
    )


async def _summarize_after(request: Request, engine, provider, model: str, params: ChatParams, chat_id: str) -> None:
    """Fold older messages into the summary after an answer, when the next question would fill
    most of the context: the next question then does not wait for it."""
    try:
        with Session(engine) as s:
            chat = s.get(Chat, chat_id)
            if chat is None or not chat.active_leaf_id:
                return
            path = chat_tree.path_to(s, chat.active_leaf_id)
            if not path or path[-1].role != "assistant" or path[-1].status != "complete":
                return
            fold = await _summary_needed(provider, model, params, chat, path, summaries.SUMMARY_AT)
            if fold is None:
                return
            upto, limit = fold
            text = await summaries.make_summary(provider, model, chat, path, upto, limit)
            if text:
                summaries.save_summary(s, chat_id, text, upto.id)
        if text:
            _sync_files(request, chat_id)
    except Exception:  # noqa: BLE001 - the next question makes it before answering if still needed
        log.warning("Summary after the answer failed", exc_info=True)


@router.post("/api/chats/{chat_id}/messages")
def send_message(chat_id: str, body: NewMessage, request: Request, session: SessionDep) -> StreamingResponse:
    chat = chat_tree.get_chat(session, chat_id)
    if not chat.model or not (chat.provider or _builtin(request, session, chat)):
        raise AppError("NO_MODEL_SELECTED")
    from ..services import myai as myai_service

    myai_service.require_trained(session, chat)  # before the question is saved
    parent_id = body.parent_id if body.parent_id is not None else chat.active_leaf_id
    if parent_id and chat_tree.get_message(session, parent_id).chat_id != chat.id:
        raise AppError("MESSAGE_NOT_FOUND", 404, message_id=parent_id)
    user = Message(chat_id=chat.id, parent_id=parent_id, role="user", content=body.content, input_source=body.source)
    session.add(user)
    session.flush()
    attachments_router.link(session, body.attachment_ids, user.id)
    if not chat.title:
        chat.title = " ".join(body.content.split())[:TITLE_LENGTH]
    session.flush()
    return _start_reply(request, session, chat, user, research=body.research)


class RegenerateBody(BaseModel):
    """Answer again with another model (this answer only; the chat keeps its own model)."""

    provider: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=500)


@router.post("/api/messages/{message_id}/regenerate")
def regenerate(
    message_id: str, request: Request, session: SessionDep, body: RegenerateBody | None = None
) -> StreamingResponse:
    """New version of an assistant reply: a sibling under the same user message."""
    msg = chat_tree.get_message(session, message_id)
    if msg.role != "assistant" or not msg.parent_id:
        raise AppError("CANNOT_REGENERATE", message_id=message_id)
    if body is not None and body.provider not in PROVIDERS:
        raise AppError("INVALID_PARAM", key="provider")
    chat = chat_tree.get_chat(session, msg.chat_id)
    target = (body.provider, body.model) if body else None
    return _start_reply(request, session, chat, chat_tree.get_message(session, msg.parent_id), target)


@router.post("/api/messages/{message_id}/continue")
def continue_reply(message_id: str, request: Request, session: SessionDep) -> StreamingResponse:
    """Go on with a stopped or interrupted answer: the request ends with the answer so far, and the
    model's new text is added to the same message (no new version)."""
    msg = chat_tree.get_message(session, message_id)
    chat = chat_tree.get_chat(session, msg.chat_id)

    def refuse(reason: str) -> AppError:
        return AppError("CANNOT_CONTINUE", 409, message_id=message_id, reason=reason)

    if msg.role != "assistant" or not msg.parent_id or not msg.content:
        raise refuse("not_an_answer")
    if msg.status not in ("stopped", "interrupted"):
        raise refuse("not_stopped")
    if chat.kind != "chat":
        raise refuse("not_a_chat")
    if chat.agent_mode or msg.pivot_json:
        # an Agent reply is several rounds; a pivot answer was translated after the model wrote it
        raise refuse("agent_or_pivot")
    if not msg.provider or not msg.model:
        raise refuse("no_model")
    if msg.provider not in PROVIDERS:
        raise refuse("provider")  # the built-in engine does not continue a stopped answer
    provider = get_provider(msg.provider, session)
    if not provider.capabilities().continue_reply:
        raise refuse("provider")

    path = chat_tree.path_to(session, msg.id)
    snap_path = [_snapshot(m) for m in path]
    project = _project(session, chat)  # the chat's folder as a project
    snap_chat = SimpleNamespace(
        system_prompt=_with_notes(session, chat, _with_project(session, chat.system_prompt, project)),
        summary=chat.summary,
        summary_upto_id=chat.summary_upto_id,
    )
    settings = settings_router.read_all(session)
    parent = chat_tree.get_message(session, msg.parent_id)
    # the same context the answer was written with: memories, corrected answers, its document excerpts
    matches = corrections.find_matches(session, parent.content) if chat.use_corrections else []
    facts = memories_router.enabled_facts(session, chat.folder_id) if chat.use_memory else []
    sources = json.loads(msg.sources_json) if msg.sources_json else {"items": []}
    recent = summaries.history_with_summary(snap_chat, snap_path)
    history = summaries.add_summary(snap_chat, chat_tree.history_for_model(snap_chat, recent), snap_path)
    if chat.use_memory:
        history = memory_service.with_memories(history, facts, propose=settings["memory.propose"])
    history = corrections.with_examples(history, matches)
    items = sources.get("items") or []
    history = rag_prompt.with_excerpts(
        history, [i for i in items if i.get("kind") != "web"], whole=bool(sources.get("whole"))
    )
    history = web_service.with_pages(history, items)
    if not history or history[-1]["role"] != "assistant":
        raise refuse("not_an_answer")

    params = ChatParams.from_dict(json.loads(chat.params_json or "{}"))
    if not provider.capabilities().context_per_request:
        params.num_ctx = None
    prefix = msg.content
    msg.status = "streaming"
    chat.active_leaf_id = msg.id
    chat.updated_at = now()
    session.add_all([msg, chat])
    session.commit()
    start = {
        "user_message": chat_tree.message_dict(parent, session),
        "assistant_message": chat_tree.message_dict(msg, session),
        "continued": True,
    }
    chat_id = chat.id
    replies = stream_reply(
        get_engine(),
        provider,
        msg.model,
        history,
        params,
        msg.id,
        start,
        on_finish=lambda: _sync_files(request, chat_id),
        prefix=prefix,
    )
    return StreamingResponse(replies, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


class EditBody(BaseModel):
    content: str = Field(min_length=1)


@router.post("/api/messages/{message_id}/edit")
def edit_and_resend(message_id: str, body: EditBody, request: Request, session: SessionDep) -> StreamingResponse:
    """New version of a user message: a sibling under the same parent, then a fresh reply."""
    original = chat_tree.get_message(session, message_id)
    if original.role != "user":
        raise AppError("CANNOT_EDIT", message_id=message_id)
    chat = chat_tree.get_chat(session, original.chat_id)
    if not chat.model or not (chat.provider or _builtin(request, session, chat)):
        raise AppError("NO_MODEL_SELECTED")
    edited = Message(chat_id=chat.id, parent_id=original.parent_id, role="user", content=body.content)
    session.add(edited)
    session.flush()
    attachments_router.copy_to(session, original.id, edited.id)
    return _start_reply(request, session, chat, edited)


@router.post("/api/messages/{message_id}/activate")
def activate(message_id: str, request: Request, session: SessionDep) -> dict:
    """Show this version: the chat follows its newest branch down to a leaf."""
    msg = chat_tree.get_message(session, message_id)
    chat = chat_tree.get_chat(session, msg.chat_id)
    chat.active_leaf_id = chat_tree.latest_leaf(session, msg).id
    session.add(chat)
    session.commit()
    _sync_files(request, chat.id)
    return chat_detail(session, chat)


@router.get("/api/messages/{message_id}/versions")
def versions(message_id: str, session: SessionDep) -> list[dict]:
    """Every version of a message (the same question answered again, by any model), oldest first:
    to read them side by side."""
    msg = chat_tree.get_message(session, message_id)
    return [chat_tree.message_dict(m) for m in chat_tree.siblings(session, msg)]


PINNED_MAX = 500


@router.get("/api/pinned")
def pinned(session: SessionDep) -> list[dict]:
    """Pinned messages of every chat, newest first, with their chat's title."""
    rows = session.exec(
        select(Message, Chat)
        .join(Chat, col(Chat.id) == col(Message.chat_id))
        .where(Message.pinned == True)  # noqa: E712
        .order_by(col(Message.created_at).desc())
        .limit(PINNED_MAX)
    )
    return [{"message": chat_tree.message_dict(m), "chat_id": c.id, "chat_title": c.title} for m, c in rows]


class PinBody(BaseModel):
    pinned: bool
    note: str | None = Field(default=None, max_length=500)  # None: keep the note as it is


@router.put("/api/messages/{message_id}/pin")
def pin(message_id: str, body: PinBody, session: SessionDep) -> dict:
    """Pin a message to the top of its chat, or unpin it."""
    msg = chat_tree.get_message(session, message_id)
    msg.pinned = body.pinned
    if body.note is not None:
        msg.pin_note = body.note.strip() or None
    session.add(msg)
    session.commit()
    session.refresh(msg)
    return chat_tree.message_dict(msg, session)


@router.post("/api/messages/{message_id}/followups")
async def followups(message_id: str, request: Request, session: SessionDep) -> dict:
    """Suggested next questions for a finished answer (made once, then kept)."""
    msg = chat_tree.get_message(session, message_id)
    chat = chat_tree.get_chat(session, msg.chat_id)
    if msg.followups_json is not None:
        return {"followups": json.loads(msg.followups_json)}
    if (
        msg.role != "assistant"
        or msg.status != "complete"
        or chat.kind != "chat"
        or not msg.parent_id
        or not settings_router.read_all(session)["chat.followups"]
    ):
        return {"followups": []}
    question = chat_tree.get_message(session, msg.parent_id).content
    provider = _chat_provider(request, session, chat, msg.provider or chat.provider)
    found = await followups_service.make(provider, msg.model or chat.model or "", question, msg.content)
    msg.followups_json = json.dumps(found, ensure_ascii=False)
    session.add(msg)
    session.commit()
    return {"followups": found}


@router.post("/api/messages/{message_id}/stop")
def stop(message_id: str) -> dict:
    return {"stopped": request_stop(message_id)}


@router.post("/api/messages/{message_id}/branch")
def branch(message_id: str, request: Request, session: SessionDep) -> dict:
    """New chat holding a copy of the conversation up to this message (Compare uses it too)."""
    msg = chat_tree.get_message(session, message_id)
    source = chat_tree.get_chat(session, msg.chat_id)
    path = chat_tree.path_to(session, msg.id)
    if any(m.status == "streaming" for m in path):
        raise AppError("CANNOT_BRANCH", message_id=message_id)
    compare = source.kind == "compare"
    chat = Chat(
        title=source.title,
        system_prompt=source.system_prompt,
        # A Compare answer continues with the model that wrote it.
        provider=msg.provider if compare and msg.provider else source.provider,
        model=msg.model if compare and msg.model else source.model,
        # Compare keeps its model list in params; a normal chat only has model settings.
        params_json=json.dumps({k: v for k, v in json.loads(source.params_json or "{}").items() if k != "targets"}),
        use_corrections=True if compare else source.use_corrections,
        use_knowledge=source.use_knowledge,
        use_web=source.use_web,
        parent_chat_id=source.id,
        branched_from_message_id=msg.id,
    )
    if source.ai_id and not compare:
        # A branch of a My AI chat keeps the same AI version and its settings.
        chat.ai_id, chat.ai_version_id = source.ai_id, source.ai_version_id
        chat.use_memory, chat.pivot_lang = source.use_memory, source.pivot_lang
    session.add(chat)
    session.flush()
    parent_id = None
    for m in path:
        copy = Message(
            chat_id=chat.id,
            parent_id=parent_id,
            **{k: getattr(m, k) for k in BRANCH_COPY_FIELDS},
        )
        session.add(copy)
        session.flush()
        attachments_router.copy_to(session, m.id, copy.id)
        parent_id = copy.id
    chat.active_leaf_id = parent_id
    session.add(chat)
    session.commit()
    session.refresh(chat)
    _sync_files(request, chat.id)
    return chat_detail(session, chat)


BRANCH_COPY_FIELDS = (
    "role",
    "content",
    "status",
    "model",
    "provider",
    "duration_ms",
    "tokens_per_sec",
    "prompt_tokens",
    "completion_tokens",
    "rating",
    "error_code",
    "corrections_used",
    "sources_json",
    "input_source",
    "pinned",
    "created_at",
)
