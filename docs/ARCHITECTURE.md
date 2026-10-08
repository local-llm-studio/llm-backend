# Architecture: core and Studio

Local LLM Studio is one backend process (FastAPI, `app/`), one frontend (`llm-frontend`) and a
desktop shell (`llm-desktop`). Later apps (for example Coding AI or Home Design AI) may reuse
the AI infrastructure. This file marks which code is that reusable **core** and which code
belongs to the **Studio** app, so the two do not grow into each other. Nothing is split into
packages yet; that happens only when a second app really starts.

## Core (reusable infrastructure)

| Area | Code | What it does |
|---|---|---|
| Providers | `app/providers/` | Ollama and LM Studio: chat streaming, tool calls, images, embeddings, pull, unload, capabilities |
| Model catalog | `app/services/catalog.py`, `app/services/pulls.py` | Recommended models per provider, Hugging Face search (on request), downloads |
| System | `app/system.py` | CPU, RAM, GPU/VRAM, disks; explicit `unavailable` readings |
| Agent | `app/agent/` + `docs/AGENT_THREAT_MODEL.md` | Tool registry, permission policy, approvals, audit log, path safety, command runner |
| Security | `app/security.py` | Origin/host guard, CSP and safe headers |
| Retrieval | `app/rag/` | Parsing, chunking, sqlite-vec store, indexer |
| Voice | `app/voice/` | Whisper STT, Lao TTS, model downloads |
| Translation | `app/translate/` | MADLAD-400 pivot translation |
| Evaluation | `app/services/evals.py` | One-model-at-a-time runner, checks, judge |
| Storage | `app/db.py`, `app/services/backup.py`, `app/extras.py` | Migrations, backups, optional extras |

## Studio (this app only)

Chats and the message tree (`routers/chats.py`, `services/chat_tree.py`, streaming, summaries,
titles), review and corrections, My AI templates, memory, compare, attachments, share and
export, stats, the Studio settings and pages.

## Rules

1. Core modules do not import Studio modules. Two known exceptions, to be cut when the core is
   extracted: `rag/indexer.py` reads settings through `routers/settings.read_all` (the
   settings store will move into the core), and `agent/loop.py` reuses the SSE helpers of
   `services/streaming.py` (they will move with it). Do not add new ones.
2. Core code returns machine-readable error codes, never translated text.
3. A new app gets its own routes (`/api/<app>/…`), its own frontend, and its own database file;
   it does not add tables to the Studio database.
4. Before a second app uses the core, revise `docs/AGENT_THREAT_MODEL.md`: several clients,
   their origins, and which app may show and approve confirmations.
5. Extract the core into a package (`local_ai_core`) at that point, not before. Until then one
   process and one repository layout stay as they are.
