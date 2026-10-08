"""SQLModel tables for every phase. Alembic migrations are the source of truth for the
schema (including CHECK constraints, FTS tables and triggers); these classes mirror it.

Messages form a tree: parent_id points to the previous message, siblings share a parent.
"""

import uuid
from datetime import UTC, datetime

from sqlmodel import Field, SQLModel

CHAT_KINDS = ("chat", "compare")
ROLES = ("system", "user", "assistant", "tool")
MESSAGE_STATUSES = ("streaming", "complete", "stopped", "error", "interrupted")
TOOL_TIERS = ("T0", "T1", "T2", "T3")
TOOL_STATUSES = ("pending", "approved", "denied", "expired", "running", "done", "failed", "cancelled")
TOOL_DECISIONS = ("user", "policy")
CORRECTION_KINDS = ("wrong_answer", "wrong_translation", "other")


def new_id() -> str:
    return uuid.uuid4().hex


def now() -> datetime:
    return datetime.now(UTC)


class Chat(SQLModel, table=True):
    __tablename__ = "chats"
    id: str = Field(default_factory=new_id, primary_key=True)
    kind: str = "chat"
    title: str = ""
    system_prompt: str = ""
    provider: str | None = None
    model: str | None = None
    params_json: str = "{}"
    summary: str | None = None
    summary_upto_id: str | None = None  # last message folded into `summary`
    title_auto: bool = True  # False once the user renames the chat
    active_leaf_id: str | None = Field(default=None, foreign_key="messages.id")
    parent_chat_id: str | None = Field(default=None, foreign_key="chats.id")
    branched_from_message_id: str | None = None
    pinned: bool = False
    use_corrections: bool = True
    use_knowledge: bool = False  # add excerpts from the user's documents (Knowledge page)
    agent_mode: bool = False  # Phase 6: the model may propose tool calls (off by default)
    use_memory: bool = True  # Phase 7: enabled memories go into the system prompt
    pivot_lang: str = ""  # Phase 7: '' off, 'en' or 'th': Lao goes through this language
    agent_grants_json: str | None = None  # "allow for this chat": {"tools": [...], "folders": [...]}
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Message(SQLModel, table=True):
    __tablename__ = "messages"
    id: str = Field(default_factory=new_id, primary_key=True)
    chat_id: str = Field(foreign_key="chats.id", ondelete="CASCADE", index=True)
    parent_id: str | None = Field(default=None, foreign_key="messages.id")
    role: str
    content: str = ""
    status: str = "complete"
    model: str | None = None
    provider: str | None = None
    duration_ms: int | None = None
    tokens_per_sec: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    rating: int | None = None
    error_code: str | None = None
    compare_group_id: str | None = None
    corrections_used: int | None = None
    sources_json: str | None = None  # document excerpts given to the model for this reply
    input_source: str = "text"  # 'voice' when the user message came from speech
    memory_proposals: str | None = None  # facts the model suggested remembering (JSON list)
    pivot_json: str | None = None  # pivot translation: {"lang", "pivot"} or {"lang", "original"}
    created_at: datetime = Field(default_factory=now)


class Correction(SQLModel, table=True):
    """A question with the answer the user says is right (Review page). Text is copied, so it
    outlives its chat; enabled corrections are shown to the model for similar questions."""

    __tablename__ = "corrections"
    id: str = Field(default_factory=new_id, primary_key=True)
    message_id: str | None = Field(default=None, foreign_key="messages.id", ondelete="SET NULL")
    chat_id: str | None = Field(default=None, foreign_key="chats.id", ondelete="SET NULL")
    question: str
    original_answer: str = ""
    corrected_answer: str
    kind: str = "wrong_answer"
    note: str = ""
    enabled: bool = True
    model: str | None = None
    provider: str | None = None
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Tag(SQLModel, table=True):
    __tablename__ = "tags"
    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(unique=True)


class ChatTag(SQLModel, table=True):
    __tablename__ = "chat_tags"
    chat_id: str = Field(foreign_key="chats.id", primary_key=True, ondelete="CASCADE")
    tag_id: int = Field(foreign_key="tags.id", primary_key=True, ondelete="CASCADE")


class SettingRow(SQLModel, table=True):
    __tablename__ = "settings"
    key: str = Field(primary_key=True)
    value_json: str


# Phase 5 (Knowledge page). Vectors live in DATA_DIR/knowledge/vectors.db (sqlite-vec).
class Document(SQLModel, table=True):
    __tablename__ = "documents"
    id: str = Field(default_factory=new_id, primary_key=True)
    name: str
    path: str
    status: str = "indexing"  # indexing | ready | error
    error_json: str | None = None  # {"code", "params"} when status is error
    size_bytes: int | None = None
    mime: str | None = None
    chunk_count: int = 0
    embed_provider: str | None = None
    embed_model: str | None = None
    dims: int | None = None
    created_at: datetime = Field(default_factory=now)


class Chunk(SQLModel, table=True):
    __tablename__ = "chunks"
    id: str = Field(default_factory=new_id, primary_key=True)
    document_id: str = Field(foreign_key="documents.id", ondelete="CASCADE", index=True)
    ordinal: int
    text: str


# Phase 6 (agent). Audit log of every tool call.
class ToolCall(SQLModel, table=True):
    __tablename__ = "tool_calls"
    id: str = Field(default_factory=new_id, primary_key=True)
    chat_id: str = Field(foreign_key="chats.id", ondelete="CASCADE", index=True)
    message_id: str | None = Field(default=None, foreign_key="messages.id")
    tool: str
    args_json: str = "{}"
    tier: str
    status: str = "pending"
    decision: str | None = None
    decided_at: datetime | None = None
    result_summary: str | None = None
    duration_ms: int | None = None
    args_hash: str | None = None  # SHA-256 of the canonical arguments; an approval must name it
    preview_json: str | None = None  # what the confirmation dialog showed (resolved paths, URL, command)
    error_json: str | None = None
    expires_at: datetime | None = None
    tainted: bool = False  # untrusted content was already in the turn when this call was proposed
    source: str = "text"  # 'voice' when the turn started from speech
    created_at: datetime = Field(default_factory=now)


class PromptTemplate(SQLModel, table=True):
    """Prompt library (Phase 7 item 30). `tags` is a JSON list of strings."""

    __tablename__ = "prompt_templates"
    id: str = Field(default_factory=new_id, primary_key=True)
    name: str
    system_prompt: str = ""
    provider: str | None = None
    model: str | None = None
    params_json: str = "{}"
    tags: str = "[]"
    # My AI: what chats started from this template use (applied when the chat is created).
    use_knowledge: bool = False
    use_memory: bool = True
    agent_mode: bool = False  # only applied while Agent mode is allowed (policy.gate)
    pivot_lang: str = ""
    purpose: str = ""  # chat | translator | coding | documents | custom (Create AI wizard)
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Memory(SQLModel, table=True):
    """A fact the user approved (Phase 7 item 36). `tags` is a JSON list of strings."""

    __tablename__ = "memories"
    id: str = Field(default_factory=new_id, primary_key=True)
    text: str
    tags: str = "[]"
    enabled: bool = True
    source_chat_id: str | None = Field(default=None, foreign_key="chats.id", ondelete="SET NULL")
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Attachment(SQLModel, table=True):
    """A file or image added to a message (Phase 7 item 32). `path` is relative to DATA_DIR."""

    __tablename__ = "attachments"
    id: str = Field(default_factory=new_id, primary_key=True)
    message_id: str | None = Field(default=None, foreign_key="messages.id", ondelete="CASCADE", index=True)
    kind: str  # 'image' | 'document'
    filename: str
    mime: str
    size: int
    path: str
    sha256: str
    text: str | None = None
    created_at: datetime = Field(default_factory=now)


# Phase 7 item 34: evaluation suite.
class EvalSet(SQLModel, table=True):
    __tablename__ = "eval_sets"
    id: str = Field(default_factory=new_id, primary_key=True)
    name: str
    created_at: datetime = Field(default_factory=now)


class EvalItem(SQLModel, table=True):
    __tablename__ = "eval_items"
    id: str = Field(default_factory=new_id, primary_key=True)
    set_id: str = Field(foreign_key="eval_sets.id", ondelete="CASCADE", index=True)
    ordinal: int = 0
    prompt: str
    reference: str = ""
    checks_json: str = "[]"  # [{"type": "contains"|"regex"|"exact", "value": str}]
    language: str = ""
    tags: str = "[]"


class EvalRun(SQLModel, table=True):
    __tablename__ = "eval_runs"
    id: str = Field(default_factory=new_id, primary_key=True)
    set_id: str = Field(foreign_key="eval_sets.id", ondelete="CASCADE", index=True)
    models_json: str = "[]"  # [{"provider", "model"}]
    judge_json: str | None = None  # {"provider", "model"} or null
    pivot_lang: str = ""  # '' = direct; 'en' / 'th' = through the pivot translation
    status: str = "running"
    error_json: str | None = None
    started_at: datetime = Field(default_factory=now)
    finished_at: datetime | None = None


class EvalResult(SQLModel, table=True):
    __tablename__ = "eval_results"
    id: str = Field(default_factory=new_id, primary_key=True)
    run_id: str = Field(foreign_key="eval_runs.id", ondelete="CASCADE", index=True)
    item_id: str | None = Field(default=None, foreign_key="eval_items.id", ondelete="SET NULL")
    model: str
    provider: str = ""
    prompt: str = ""  # copied, so results outlive edits of the set
    output: str = ""
    error_code: str | None = None
    latency_ms: int | None = None
    tokens_per_sec: float | None = None
    auto_score: float | None = None
    checks_json: str | None = None  # per-check pass/fail
    manual_rating: str | None = None  # 'good' | 'ok' | 'bad' — the main score
    judge_score: float | None = None  # 1-5 from an LLM judge: a hint, never ground truth
    notes: str = ""
