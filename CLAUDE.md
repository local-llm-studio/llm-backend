# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Backend of **Local LLM Studio**: a private, local-only chat app for Ollama and LM Studio. The full
specification is `../PROMPT.md` (phases, data model, rules); `../PHASE9.md` (My AI and training),
`../TASK_MODE_SPLIT.md` and `../INFORMATION_ARCHITECTURE.md` (where things live) add to it.
The frontend lives in `../llm-frontend` (its own CLAUDE.md). Phase 1 is done; do not start a phase
without the user's approval, and never start Phase 6 (agent) before its threat model is approved.

## Commands

Run from `llm-backend/`, always with the venv (Python 3.11, python.org build; avoid the Microsoft
Store Python, it redirects `%APPDATA%` writes).

```bat
.venv\Scripts\python -m app.main                 :: run (binds 127.0.0.1, port 8765 or next free)
set DEV_ORIGIN=http://localhost:5173             :: needed before app.main when using the Vite dev server
.venv\Scripts\python -m pytest -q -n auto        :: all tests, in parallel (pytest-xdist)
.venv\Scripts\python -m pytest tests/test_search.py::test_thai_lao_and_english_substrings -q
.venv\Scripts\python -m ruff check . && .venv\Scripts\python -m ruff format --check .
start.bat / start-hidden.vbs                     :: production launch (needs ../llm-frontend/dist)
```

Test against a real server without touching user data: `DATA_DIR=<temp dir> PORT=8799 .venv/Scripts/python -m app.main`.
On Git Bash, pass non-ASCII request bodies with `curl --data-binary @file.json`; inline `-d` mangles Thai/Lao.

## Architecture

- `app/main.py` - `create_app(cfg, port)`: lifespan runs Alembic migrations (backing up `app.db`
  first when behind head), then marks leftover `streaming` messages `interrupted`. `run()` takes the
  single-instance lock, picks the port, writes `DATA_DIR/runtime.json`. Under pythonw output goes to
  `DATA_DIR/app.log`. FastAPI also serves `../llm-frontend/dist` with an SPA fallback.
- `app/config.py` - every path derives from `DATA_DIR` (default `%APPDATA%\LocalLLMStudio`). No
  hard-coded paths elsewhere.
- `app/security.py` - `OriginGuard` (pure ASGI, so it covers SSE) rejects any Host other than
  `127.0.0.1|localhost|[::1]:<port>` and any Origin other than the app's own (plus `DEV_ORIGIN`).
  `validate_base_url` allows provider URLs on localhost only, unless the host is listed in `HOST_ALLOWLIST`.
- `app/errors.py` - `AppError(code, status, **params)` gives `{"error": {"code", "params"}}`. The
  server never sends translated sentences; the frontend maps codes to text. A new code needs
  `errors.<CODE>` in all three locale files.
- `app/providers/` - `base.Provider` interface (`list_models`, `stream_chat`, `list_loaded`,
  `capabilities`). `stream_chat` yields `ChatEvent`s (text, reasoning, final usage). Ollama:
  `/api/tags`, `/api/ps`, `/api/chat` NDJSON. LM Studio: native `/api/v1/models` (0.4.0+, sets
  `native_api`, falls back to `/v1/models`), chat via OpenAI `/v1/chat/completions` SSE. Capability
  flags must be verified against the real API/docs; if unsure, set false. There is no generic proxy.
- `app/services/streaming.py` - `stream_reply` turns provider events into SSE (`start`, `thinking`,
  `delta`, `done`/`error`), saves text every ~250 ms/200 chars, and handles Stop (`request_stop`)
  even while waiting for the first token, plus client disconnect. It always finishes the row as
  complete/stopped/error. Reasoning is not saved, but it starts the tokens/sec clock.
- `app/services/chat_tree.py` - messages form a tree. The chat shows `path_to(active_leaf_id)`.
  Regenerate adds an assistant sibling, edit-and-resend adds a user sibling, and
  `activate` follows `latest_leaf`. `message_dict(m, session)` adds `version {index,count,ids}`.
- `app/services/` - `search.py` (FTS5 trigram, phrase-quoted, LIKE below 3 chars, snippets marked
  with `\x02..\x03`), `chatlogs.py` (prototype-format `chat_logs/<date>_<id>.json|.md`, atomic,
  synced from routers), `exporting.py`/`importing.py` (full-tree JSON; prototype ids become
  `uuid5`, so re-imports skip), `share.py` (HTML via markdown-it with HTML off, http/https/mailto
  links only, images as links, CSP meta), `redact.py`.
- `app/services/corrections.py` + `app/routers/review.py` - answer review (Review page). Ratings
  (`PUT /api/messages/{id}/rating`), corrections (question + corrected answer, text copied so they
  outlive their chat). Models do not learn by themselves: in `_start_reply`, when
  `chat.use_corrections` is on, `find_matches` picks up to 3 enabled corrections whose question is
  similar to the new one (Dice over character trigrams, so Lao/Thai need no word splitting) and
  `with_examples` appends them to the single system message. `messages.corrections_used` records
  how many. `POST /api/dataset/export` writes JSONL (chat-message format) from corrections and/or
  answers rated good, with optional redaction, for fine-tuning outside the app.
- Phase 4:
  - `app/services/pulls.py` `PullManager` (in `app.state.pulls`): model downloads run by the
    provider as asyncio tasks; the Models page polls `GET /api/pulls`. Providers implement
    `pull`/`delete_model`/`unload` only with documented endpoints (LM Studio: download + status
    polling, unload per `loaded_instances[].id`, no delete, no cancel).
  - `POST /api/messages/{id}/branch` copies the path into a new chat (`parent_chat_id`).
  - `app/routers/compare.py`: a run is a chat with `kind='compare'` (targets in `params_json`),
    answers are siblings under one user message; `_start_reply(..., target=(provider, model))`.
    Compare chats are excluded from the chat list, search and chat_logs.
  - `app/services/summaries.py`: `Provider.complete` (non-streamed text, reasoning dropped) for
    model-written titles (SSE `title` after `done`, only while `chats.title_auto`) and summaries
    (`chats.summary` + `summary_upto_id`, used only when that message is on the current path;
    triggered at 75% of a known context window, newest 6 messages kept). `_start_reply` works on
    plain snapshots because the DB session is closed while the generator runs.
  - `tests/conftest.py` turns `chat.auto_title` off so provider call counts stay exact.
- Phase 5 (`app/rag/`, the `rag` extra; never import sqlite_vec/pypdf/defusedxml at module
  level, `deps.require()` raises `RAG_EXTRA_MISSING`):
  - `parse.py` (PDF via pypdf, DOCX via zipfile + defusedxml with a size guard, TXT/MD),
    `chunk.py` (character-based), `store.py` (`VectorStore`: sqlite-vec in
    `DATA_DIR/knowledge/vectors.db`, one `vec_<dims>` table per vector size, cosine).
  - `indexer.py` `Indexer` (in `app.state.indexer`): one asyncio job per document, embeddings via
    `Provider.embed` (Ollama `/api/embed`, LM Studio `/v1/embeddings`), progress in memory,
    `mark_interrupted` at startup; `search` only returns documents indexed with the current
    `rag.embed_model`.
  - `app/routers/knowledge.py`: upload is the raw body + `filename` (stored as
    `knowledge/files/<id><ext>`). `_start_reply` adds excerpts via `rag/prompt.with_excerpts`
    when `chats.use_knowledge`; `messages.sources_json` keeps them (failures are reported in
    `sources.error`, the reply still runs). Tests skip when the extra is not installed.
- Phase 6 (`app/agent/`, see `docs/AGENT_THREAT_MODEL.md`; change nothing there without
  re-reading it):
  - `loop.agent_reply` replaces `stream_reply` when the chat has `agent_mode` and
    `_agent_state` says available (master switch on, not elevated, `Provider.supports_tools`).
    Per call: audit row → gate → `schema.validate` → repeat check → `tool.preview` → `policy.decide`
    → maybe `Approvals` wait (SSE `tool_pending`) → run → result wrapped as untrusted. Any tool
    result (or document excerpts) taints the turn: every later call asks.
  - `policy.py` is pure; tiers are fixed in `Tool` definitions (`builtin.py` T0/T1, `files.py`
    T2 + delete, `command.py` run_command). `paths.resolve_in_roots` is the only way to turn a
    model path into a real path; tools call `preview` again in `run` and refuse
    `CHANGED_SINCE_APPROVAL` if it differs from `ctx.approved_preview`.
  - Agent settings are one `settings` row (`agent.config`) written only by
    `PUT /api/agent/settings` (`agent/config.py`), never by `PATCH /api/settings`.
  - Approve/deny routes are `async def` (they resolve a future on the event loop). TestClient
    buffers SSE, so HTTP tests send the message in a thread and approve from the main thread.
- Phase 7 (spec removed after it was done, see git history; items 39/40 not built, no LAN access):
  - `routers/stats.py` (SQL aggregates of `messages`, days on the PC's clock), `services/backup.py`
    + `routers/backup.py` (SQLite backup API, safe zip extraction, `inspect` before `restore`,
    hourly `scheduled_backups` task; restore disposes and re-inits the engine).
  - `routers/myai.py` + `services/myai.py`: the user's own models. One folder per AI under a root
    (setting `myai.folder`, else LM Studio's models folder/my-ai, else DATA_DIR/ais; tests patch
    `default_root`), `ai.json` written atomically, deletion only when `ai.json` names the AI.
    `PATCH /api/chats/{id}` with `ai_id` copies the latest version's settings into the chat
    (streaming is unchanged) and `LOCKED_BY_AI` fields are refused while it is set.
  - `training/` (not part of the `app` package): QLoRA scripts run in `.venv-train`, never in the
    app's `.venv` (CPU torch for speech). Heavy imports stay inside `main()`; the pure parts are
    tested in `tests/test_training.py`. `POST /api/myai/{id}/register` turns
    `versions/<run>/version.json` into a trained version (SHA-256 and Ollama checked).
  - `routers/memories.py` + `services/memory.py` (`<remember>` tags are moved out of the saved
    answer into `messages.memory_proposals`; nothing is saved without the user).
  - `services/attachments.py` + `routers/attachments.py`: magic-byte typing, files per sha256,
    document text in the row, images only when `Provider.supports_vision`; attachments taint
    Agent turns. Share: `include_images` / `strip_image_metadata`.
  - `services/evals.py` (`EvalRunner` in `app.state.evals`, one model at a time, unload between)
    and `routers/evals.py`; the manual rating is the score.
  - `translate/` (`Translator` in `app.state.translator`, MADLAD via CTranslate2, the `translate`
    extra; download through `voice.models.Downloads` kind "translate" with a pinned revision).
    `_start_reply` translates Lao questions when `chats.pivot_lang` is set; `_snapshot` feeds the
    model the pivot texts of earlier turns.
  - `extras.py` (fixed pip lists for the setup wizard; a test checks them against pyproject),
    `security.SecurityHeaders` (strict CSP unless a route sets its own), `services/updates.py`
    (off by default, only the version is sent, SHA256SUMS required, redirects only to GitHub
    hosts, never installs).
  - `services/catalog.py` + `routers/catalog.py`: recommended GGUF repos (checked on HF) and an
    on-request HF search (`/api/models?filter=gguf`); `/api/catalog/download` turns repo + quant
    into the provider's name (`hf.co/...:Q4_K_M` for Ollama, link + `quantization` for LM Studio).
  - `tests/conftest.py` also turns `memory.propose` off (it adds a note to every system prompt).
- `app/system.py` - `/api/system` readings (CPU from the registry, psutil, NVML for the first NVIDIA
  GPU, disk space for DATA_DIR and model folders). Each reading is `{status: ok|unavailable,
  reason}` and is never 0 or guessed. `SystemCache` holds a value for 2 s.
- `app/voice/` - the optional `voice` extra; never import faster-whisper/transformers/torch at module
  level (`deps.require` raises `VOICE_EXTRA_MISSING`).
  - `models.py`: explicit downloads only, into `DATA_DIR/models`. A `.complete` marker means a model
    is present, and loading never touches the network.
  - `stt.WhisperService`: lazy, locked, GPU int8_float16 first, CPU int8 fallback at load and run
    time, explicit lo/th/en.
  - `tts.LaoTTS`: MMS-TTS on CPU, ~200-char chunks into one WAV.
  - `main.unload_idle_voice` frees both after the idle time.
  - Tests inject fake loaders, so torch is not needed.
- `migrations/` - schema for all phases lives in `0001` as plain SQL (CHECK constraints, FTS tables
  and triggers). Messages are indexed only once not `streaming`. Never use `batch_alter_table` on
  `messages`: rebuilding the table drops the FTS triggers. Use plain `ALTER TABLE`, as in `0002`, `0003` (`corrections` table) `0004` (titles, summaries), `0005` (knowledge), `0006` (agent), then Phase 7: `0007` templates, `0008` memories, `0009` attachments, `0010` evals, `0011` pivot, `0012` (template flags), `0013` (drops `prompt_templates`: the prompt library was removed), `0014` (My AI: `ai_profiles`, `ai_versions`, `chats.ai_id` / `ai_version_id` without FK so they can be dropped).
  `app/models.py` mirrors the schema; migrations are the source of truth.
- Tests use `conftest.py` fixtures `cfg` (temp `DATA_DIR`) and `client` (TestClient on
  `http://127.0.0.1:8765`, so the Origin guard passes). Provider HTTP is mocked with `respx`.

## Rules from PROMPT.md that are easy to break

- Never call anything except the configured local providers. No chat content or system info may
  leave the machine. No share links or LAN access; sharing only produces files.
- Optional features sit behind extras (`voice`, `rag`, `agent`, `translate` in `pyproject.toml`). The core must import and
  run without them, and must return a clear `*_EXTRA_MISSING` code instead of failing.
- `GET /api/system` (Phase 2) must return an explicit `unavailable` status with a reason, never 0
  or invented values.
- Do not invent APIs or package versions; check installed versions and official docs, and say when
  unsure.
- Backend tests are required for providers (mocked HTTP), tree operations, streaming persistence,
  search (Thai/Lao), import/export without duplicates, share escaping and redaction, migrations.

## Open issues (postponed by the user; do later)

- **Lao speech recognition does not work yet** (PROMPT.md Phase 2 item 8). Tested 2026-10-08 with
  a 5 s Lao clip made by our MMS-TTS (`/api/voice/tts`), sent to `/api/voice/transcribe?lang=lo`.
  The test ran on the dev PC (GTX 1650 Ti 4 GB, so Whisper was on CPU because of `VRAM_LOW`).
  - large-v3, `language="lo"`, no prompt: right words but in **Thai script**, e.g.
    "สบายดี คอยสื่อ…" instead of "ສະບາຍດີ ຂ້ອຍຊື່…" (30 s for 5 s of audio).
  - small, with the Lao-script `initial_prompt` (`stt.SCRIPT_PROMPTS["lo"]`): **garbage** Lao
    letters mixed with words like "driver"/"orang"/"solamente", and 77–105 s. small cannot do Lao.
  - Not tested yet: large-v3 *with* the Lao prompt; real (human) Lao speech.
  - Options to evaluate:
    1. large-v3 with the prompt.
    2. Convert Thai script to Lao script after transcription (lossy).
    3. A Whisper model fine-tuned for Lao. Find it and check the licence first; do not guess a
       repo name.
    4. If nothing works, warn in the UI that Lao recognition needs large-v3 and may come out in
       Thai script.
  - The synthetic TTS voice is a harder test than real speech; confirm with a real recording.

## Git and workflow

- One git repo at `D:\local-llm-studio` (root holds the specification files). Each
  folder is pushed to its own GitHub repo with subtree splits, and only when the user asks:
  `git subtree split --prefix=llm-backend -b split/backend && git push backend split/backend:main`
  (same with `llm-frontend` and the `frontend` remote).
- Never add `Co-Authored-By: Claude` or any Claude attribution to commits or PRs.
- Work in small steps; commit after each step; tell the user what to verify by hand, including
  switching the UI to Lao and Thai.
