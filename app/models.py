"""SQLModel tables for the whole app. Alembic migrations are the source of truth for the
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
    temporary: bool = False  # not listed, searched or saved to files; no memories; deleted on leave
    use_web: bool = True  # the model may search the web before answering (pages are untrusted)
    agent_mode: bool = False  # the model may propose tool calls (off by default)
    use_memory: bool = True  # enabled memories go into the system prompt
    use_notes: bool = True  # in a project: the user's notes of the project go into the system prompt
    pivot_lang: str = ""  # '' off, 'en' or 'th': Lao goes through this language
    agent_grants_json: str | None = None  # "allow for this chat": {"tools": [...], "folders": [...]}
    # My AI: the AI and the version this chat uses; while set, its settings are locked
    ai_id: str | None = None
    ai_version_id: str | None = None
    folder_id: str | None = None  # chat list folder (chat_folders.id), or none
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class ChatFolder(SQLModel, table=True):
    """A folder in the chat list. Deleting it keeps its chats (their folder_id becomes NULL)."""

    __tablename__ = "chat_folders"
    id: str = Field(default_factory=new_id, primary_key=True)
    name: str
    # projects: added to the system prompt of its chats; the Knowledge documents its
    # chats search (JSON list of ids; None: all documents)
    instructions: str = ""
    document_ids_json: str | None = None
    # T-20: a folder on this PC its Agent-mode chats may use, like an allowed folder
    root_path: str | None = None
    icon: str = ""  # an emoji shown before its name; empty = a folder icon
    # its part of the work (e.g. "the backend and its API"): its chats keep to it, and the chats of
    # linked projects leave that part to it
    role: str = ""
    # what a new chat of the project starts with: {"provider", "model", "ai_id"} (JSON), or none
    defaults_json: str | None = None
    # "Summarize the project": done, decided and still to do, written by a model on a click
    summary: str | None = None
    summary_at: datetime | None = None
    # linked projects (JSON list of ids, kept both ways): its chats also use their memories,
    # summaries and documents
    links_json: str | None = None
    created_at: datetime = Field(default_factory=now)


class ProjectNote(SQLModel, table=True):
    """A note in a project (its Notes tab): a title and Markdown text, written by the user."""

    __tablename__ = "project_notes"
    id: str = Field(default_factory=new_id, primary_key=True)
    project_id: str = Field(index=True)  # chat_folders.id; deleted with the project
    icon: str = ""  # an emoji before its title
    title: str = ""
    body: str = ""  # Markdown: what a project chat reads
    doc_json: str | None = None  # the editor's blocks (JSON); body is made from them
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Video(SQLModel, table=True):
    """A video made on the Video page: queued, running, done or failed."""

    __tablename__ = "videos"
    id: str = Field(default_factory=new_id, primary_key=True)
    prompt: str
    model_prompt: str | None = None  # what the video model was given (English), when it differs
    image_path: str | None = None  # the start picture (an attachment file), for picture-to-video
    width: int
    height: int
    frames: int
    steps: int
    seed: int
    status: str = "queued"  # queued | running | done | failed | stopped
    step: int = 0
    error_code: str | None = None
    error_detail: str | None = None
    path: str | None = None  # videos/<id>.mp4 under DATA_DIR
    duration_ms: int | None = None
    created_at: datetime = Field(default_factory=now)


class RemoteDevice(SQLModel, table=True):
    """A phone paired over home Wi-Fi (T-21). Only the device key's SHA-256 is
    kept; removing the row signs the phone out at once."""

    __tablename__ = "remote_devices"
    id: str = Field(default_factory=new_id, primary_key=True)
    name: str
    key_hash: str = Field(unique=True)
    created_at: datetime = Field(default_factory=now)
    last_seen: datetime | None = None


class Prompt(SQLModel, table=True):
    """A saved prompt: put into the message box with "/" or the Prompts button."""

    __tablename__ = "prompts"
    id: str = Field(default_factory=new_id, primary_key=True)
    title: str
    text: str
    plugin_id: str | None = Field(default=None, foreign_key="plugins.id")  # added by a plugin
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Plugin(SQLModel, table=True):
    """A bundle of skills and saved prompts (nothing in it runs, T-19)."""

    __tablename__ = "plugins"
    id: str = Field(default_factory=new_id, primary_key=True)
    slug: str
    name: str
    description: str = ""
    version: str = ""
    source: str  # catalog | import
    requires_json: str = "[]"  # connectors it needs (shown only), e.g. ["notion"]
    enabled: bool = True
    created_at: datetime = Field(default_factory=now)


class Skill(SQLModel, table=True):
    """Instructions the chat's model follows when the message fits them."""

    __tablename__ = "skills"
    id: str = Field(default_factory=new_id, primary_key=True)
    name: str  # unique slug, also typed as /name
    description: str
    body: str
    enabled: bool = True
    source: str  # catalog | user | import | plugin
    plugin_id: str | None = Field(default=None, foreign_key="plugins.id")
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Canvas(SQLModel, table=True):
    """A document or code edited beside a chat; versions_json is a list of
    {"text", "note", "created_at"} (the last one is current)."""

    __tablename__ = "canvases"
    id: str = Field(default_factory=new_id, primary_key=True)
    chat_id: str | None = Field(default=None, foreign_key="chats.id")
    title: str
    language: str = ""
    versions_json: str = "[]"
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Schedule(SQLModel, table=True):
    """A prompt run hourly, daily or weekly into its own chat (local time)."""

    __tablename__ = "schedules"
    id: str = Field(default_factory=new_id, primary_key=True)
    title: str
    prompt: str
    every: str  # hourly | daily | weekly
    at_time: str = "08:00"  # HH:MM, local time (daily, weekly)
    weekday: int = 0  # 0 = Monday (weekly)
    provider: str
    model: str
    use_web: bool = True
    enabled: bool = True
    chat_id: str | None = Field(default=None, foreign_key="chats.id")
    last_run: datetime | None = None
    last_error: str | None = None
    created_at: datetime = Field(default_factory=now)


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
    followups_json: str | None = None  # suggested next questions (JSON list)
    skills_json: str | None = None  # the skill(s) used for this answer
    pivot_json: str | None = None  # pivot translation: {"lang", "pivot"} or {"lang", "original"}
    reasoning: str | None = None  # the model's thinking before the answer; never sent back to it
    reasoning_ms: int | None = None  # first to last reasoning piece, measured
    first_token_ms: int | None = None  # request to the first piece (model load + reading the prompt)
    load_ms: int | None = None  # loading the model, when the provider says (Ollama)
    error_params_json: str | None = None  # the error's details (e.g. why a picture failed)
    prompt_parts_json: str | None = None  # characters per part of the prompt, and what was cut
    pinned: bool = False  # shown in the strip at the top of the chat
    pin_note: str | None = None  # why it was pinned (Pinned page)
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


# Knowledge page. Vectors live in DATA_DIR/knowledge/vectors.db (sqlite-vec).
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
    # added through a project's folder: that project's only (not on the Documents page, not
    # searched by other chats); deleted with the project
    project_id: str | None = Field(default=None, foreign_key="chat_folders.id", ondelete="SET NULL")


class Chunk(SQLModel, table=True):
    __tablename__ = "chunks"
    id: str = Field(default_factory=new_id, primary_key=True)
    document_id: str = Field(foreign_key="documents.id", ondelete="CASCADE", index=True)
    ordinal: int
    text: str


# Agent. Audit log of every tool call.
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


class AgentSnapshot(SQLModel, table=True):
    """What a finished T2 call changed, for undo. `stored` is the old content's file
    under DATA_DIR/agent/snapshots (None: there was none, or it was pruned)."""

    __tablename__ = "agent_snapshots"
    id: str = Field(default_factory=new_id, primary_key=True)
    call_id: str = Field(foreign_key="tool_calls.id", ondelete="CASCADE", unique=True)
    chat_id: str = Field(foreign_key="chats.id", ondelete="CASCADE", index=True)
    tool: str
    kind: str  # content | move | copy
    path: str
    other_path: str | None = None  # move: where it went; copy: the copy
    existed: bool = False  # content: the file was there before
    stored: str | None = None
    bytes: int = 0
    after_sha256: str | None = None  # the result; undo refuses when it changed since
    created_at: datetime = Field(default_factory=now)
    undone_at: datetime | None = None


class AgentBenchRun(SQLModel, table=True):
    """One model's readiness test (app/agent/bench_tasks.py)."""

    __tablename__ = "agent_bench_runs"
    id: str = Field(default_factory=new_id, primary_key=True)
    provider: str
    model: str
    status: str = "running"  # running | finished | cancelled | failed | interrupted
    passed: int = 0
    total: int = 0
    results_json: str = "[]"  # [{id, passed, reason, steps, seconds, answer}]
    error_json: str | None = None
    started_at: datetime = Field(default_factory=now)
    finished_at: datetime | None = None


class AgentTask(SQLModel, table=True):
    """A long task in one folder. Its turns live in a hidden chat (kind 'compare')."""

    __tablename__ = "agent_tasks"
    id: str = Field(default_factory=new_id, primary_key=True)
    chat_id: str = Field(foreign_key="chats.id", ondelete="CASCADE", unique=True)
    goal: str
    folder: str
    provider: str
    model: str
    status: str = "running"  # running | paused | done | failed | stopped
    plan_json: str = "[]"  # [{text, status: todo|doing|done}], kept by the model (update_plan)
    steps: int = 0
    max_steps: int = 100
    max_minutes: int = 60
    allow_edits: bool = False  # T2 in the task folder without asking (not overwrites, edits, T3)
    # the project it was started from (T-20c): its folder is inside that project's folder
    project_id: str | None = Field(default=None, index=True)
    report: str = ""
    error_json: str | None = None
    created_at: datetime = Field(default_factory=now)
    started_at: datetime | None = None
    finished_at: datetime | None = None


class AIProfile(SQLModel, table=True):
    """My AI: one of the user's own models. `method` is how it is made: 'scratch'
    (trained from zero), 'finetune' (from a downloaded base model) or 'distill' (a teacher AI
    helps). `folder` is its own folder (absolute), named by `slug`."""

    __tablename__ = "ai_profiles"
    id: str = Field(default_factory=new_id, primary_key=True)
    name: str
    slug: str = Field(unique=True)
    icon: str = ""  # an emoji shown instead of the name's first letter; empty = the letter
    method: str
    base_provider: str | None = None
    base_model: str | None = None
    teacher_provider: str | None = None  # 'ollama', 'lmstudio' or 'myai' (then teacher_model is an AI id)
    teacher_model: str | None = None
    system_prompt: str = ""
    params_json: str = "{}"
    use_knowledge: bool = False
    use_memory: bool = True
    example_bank: bool = True  # similar reviewed examples in its chats' prompts
    agent_mode: bool = False  # applied to a chat only while Agent mode is allowed
    pivot_lang: str = ""
    license_note: str = ""  # what the user wrote about the base / teacher licenses
    eval_set_id: str | None = None  # its evaluation set: never trained on, used to compare versions
    status: str = "draft"  # draft | ready | archived
    folder: str
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class AIVersion(SQLModel, table=True):
    """An immutable snapshot. kind 'config' = settings only; 'adapter' / 'merged' come from
    training with the file and its hash."""

    __tablename__ = "ai_versions"
    id: str = Field(default_factory=new_id, primary_key=True)
    ai_id: str = Field(foreign_key="ai_profiles.id", ondelete="CASCADE", index=True)
    version: int
    kind: str = "config"
    config_json: str
    artifact_path: str | None = None
    sha256: str | None = None
    notes: str = ""
    created_at: datetime = Field(default_factory=now)


class Memory(SQLModel, table=True):
    """A fact the user approved. `tags` is a JSON list of strings."""

    __tablename__ = "memories"
    id: str = Field(default_factory=new_id, primary_key=True)
    text: str
    tags: str = "[]"
    enabled: bool = True
    source_chat_id: str | None = Field(default=None, foreign_key="chats.id", ondelete="SET NULL")
    # a project's memory: used only in that project's chats (deleted with the project); none = everywhere
    project_id: str | None = Field(default=None, index=True)
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Attachment(SQLModel, table=True):
    """A file or image added to a message. `path` is relative to DATA_DIR."""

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


# Evaluation suite.
class EvalSet(SQLModel, table=True):
    __tablename__ = "eval_sets"
    id: str = Field(default_factory=new_id, primary_key=True)
    name: str
    created_at: datetime = Field(default_factory=now)
    # a locked set cannot be edited; "new version" copies it (version + 1)
    locked: bool = False
    version: int = 1
    parent_id: str | None = None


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
    set_hash: str | None = None  # SHA-256 of the set's items when the run started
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


class CerRun(SQLModel, table=True):
    """One CER test of a speech model on a voice's accepted takes."""

    __tablename__ = "cer_runs"
    id: str = Field(default_factory=new_id, primary_key=True)
    voice_id: str = Field(foreign_key="voices.id", ondelete="CASCADE", index=True)
    model: str  # voice.whisper_model value, e.g. "large-v3" or "lao-buzzasr"
    language: str = ""  # only takes in this language; "" = all
    status: str = "running"  # running | done | failed | cancelled
    takes: int = 0
    cer: float | None = None  # edits / characters over all takes
    seconds: float | None = None
    device: str | None = None
    error: str | None = None
    results_json: str = "[]"  # [{take_id, text, heard, cer, seconds}]
    created_at: datetime = Field(default_factory=now)


class BlindSession(SQLModel, table=True):
    """One person's blind A/B rating of an evaluation run. The seed fixes the
    pairs' order and sides; model names are shown only after `finished_at` is set."""

    __tablename__ = "blind_sessions"
    id: str = Field(default_factory=new_id, primary_key=True)
    run_id: str = Field(foreign_key="eval_runs.id", ondelete="CASCADE", index=True)
    rater: str
    seed: int
    created_at: datetime = Field(default_factory=now)
    finished_at: datetime | None = None


class BlindVote(SQLModel, table=True):
    __tablename__ = "blind_votes"
    id: str = Field(default_factory=new_id, primary_key=True)
    session_id: str = Field(foreign_key="blind_sessions.id", ondelete="CASCADE", index=True)
    pair_key: str  # the two results' ids, sorted
    model_a: str  # "provider:model" shown as A
    model_b: str
    choice: str  # 'a' | 'b' | 'tie'
    created_at: datetime = Field(default_factory=now)


class Voice(SQLModel, table=True):
    """Voice Studio: a voice that belongs to a named person. `id` is a short safe code that also
    names its folder (never the display name). `consent_json` records the speaker's consent; no
    recording, dataset or model is made without it."""

    __tablename__ = "voices"
    id: str = Field(primary_key=True)
    folder_path: str
    name: str
    icon: str = ""  # an emoji shown instead of the name's first letter; empty = the letter
    speaker_name: str
    languages_json: str = "[]"
    consent_json: str = "{}"
    status: str = "draft"  # draft | recording | ready | archived
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class VoiceSession(SQLModel, table=True):
    """One recording sitting: the microphone and the audio settings asked for and applied."""

    __tablename__ = "voice_sessions"
    id: str = Field(default_factory=new_id, primary_key=True)
    voice_id: str = Field(foreign_key="voices.id", ondelete="CASCADE", index=True)
    started_at: datetime = Field(default_factory=now)
    device_label: str = ""
    sample_rate: int
    channels: int
    requested_constraints_json: str = "{}"
    applied_constraints_json: str = "{}"
    room_note: str = ""
    distance_note: str = ""
    notes: str = ""
    app_version: str = ""


class VoiceTake(SQLModel, table=True):
    """One recorded sentence. The WAV in recordings/ is the original and is never overwritten;
    trimming is stored as points in quality_json."""

    __tablename__ = "voice_takes"
    id: str = Field(default_factory=new_id, primary_key=True)
    voice_id: str = Field(foreign_key="voices.id", ondelete="CASCADE", index=True)
    session_id: str | None = Field(default=None, foreign_key="voice_sessions.id", ondelete="SET NULL")
    language: str
    text: str
    audio_path: str  # relative to the voice folder
    duration_ms: int
    sample_rate: int
    quality_json: str = "{}"
    review_status: str = "unreviewed"  # unreviewed | accepted | rejected
    created_at: datetime = Field(default_factory=now)


class VoiceModel(SQLModel, table=True):
    """What speaks with a voice: kind 'reference' (a reference clip an engine clones from) or
    'finetuned' (a trained model). Files in the voice's models/<id>/ with a manifest and hash."""

    __tablename__ = "voice_models"
    id: str = Field(default_factory=new_id, primary_key=True)
    voice_id: str = Field(foreign_key="voices.id", ondelete="CASCADE", index=True)
    engine: str
    kind: str  # reference | finetuned
    artifact_path: str  # relative to the voice folder
    sha256: str
    license_note: str = ""
    measured_json: str = "{}"
    created_at: datetime = Field(default_factory=now)


class VoiceEval(SQLModel, table=True):
    """A listening session (V6). The session row (rater "") holds the hidden key and status in
    scores_json; each rater's scores are a row with the same session_id."""

    __tablename__ = "voice_evals"
    id: str = Field(default_factory=new_id, primary_key=True)
    voice_id: str = Field(foreign_key="voices.id", ondelete="CASCADE", index=True)
    model_id: str | None = Field(default=None, foreign_key="voice_models.id", ondelete="SET NULL")
    session_id: str | None = None
    rater: str = ""
    scores_json: str = "{}"
    created_at: datetime = Field(default_factory=now)
