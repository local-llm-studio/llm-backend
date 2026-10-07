# Local LLM Studio

A private chat app for local LLMs (Ollama and LM Studio) that runs entirely on your Windows PC.
Every chat is saved locally. No chat content or system information leaves the machine.

Status: **Phase 1 (core) complete**, waiting for review. Voice and system info are Phase 2.

## What works (Phase 1)

- Chat with Ollama or LM Studio, chosen per chat, with streaming replies, Stop, tokens/sec,
  and clear errors (provider not reachable, model not installed, reply interrupted).
- Per chat: system prompt (new chats inherit the last one), temperature, max tokens, context length
  (Ollama only; LM Studio sets it when the model is loaded) and a context meter that warns at 80%.
- Markdown and code blocks with Copy; Regenerate; Edit and resend; a version switcher (2/3).
- Chat list: pin, rename, tags, delete; full-text search, including Thai and Lao substrings.
- Every chat is saved to SQLite and, unless switched off in Settings, to `DATA_DIR\chat_logs\`
  as `.json` + `.md` (same format as the old logger).
- Export one chat (JSON/Markdown) or all chats (JSON); import this app's JSON or the old logger's
  JSON without duplicates.
- Share a chat as a self-contained HTML page or Markdown file, with optional best-effort hiding of
  emails, phone numbers and Thai ID numbers. **The hiding is not guaranteed: check the file before
  you send it.** PDF is not offered: it would need heavy extra software; print the HTML page to PDF
  from a browser instead.
- UI in English, Lao and Thai (Lao and Thai are AI-drafted), theme follows system or light/dark.

## Layout

| Folder | What |
|---|---|
| `llm-backend/` | This folder. FastAPI + SQLite (SQLModel, Alembic). Serves the built frontend in production. Start scripts live here. |
| `../llm-frontend/` | React + TypeScript + Vite, Tailwind CSS, shadcn/ui-style components, react-i18next. See its README. |
| `../ui-mockup.html`, `../PROMPT.md` | Visual design reference and project specification. |

## Prerequisites

- **Python 3.11+** from python.org. Avoid the Microsoft Store Python: it can redirect writes to
  `%APPDATA%` into its own sandbox folder, which breaks the data folder.
- **Node.js 22.13 or newer** (22.17 tested) and **pnpm** 10 (`npm install -g pnpm@10.29.2`; the version is pinned in `llm-frontend/package.json`).
- **Ollama** and/or **LM Studio** running locally.
- SQLite **3.34+** inside Python, for Thai/Lao search (trigram tokenizer). Check with:
  `python -c "import sqlite3; print(sqlite3.sqlite_version)"`

## Install

```bat
cd llm-backend
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"

cd ..\llm-frontend
pnpm install
pnpm build
```

Optional extras (later phases; the core app runs without them):

```bat
cd llm-backend
.venv\Scripts\python -m pip install -e ".[voice]"   :: speech recognition and Lao read-aloud (Phase 2)
```

## Run

**Production** (one process, http://127.0.0.1:8765): double-click `llm-backend\start.bat`, or `llm-backend\start-hidden.vbs`
to run without a console window. To start at logon, press Win+R, type `shell:startup`, and put a
shortcut to `llm-backend\start-hidden.vbs` in that folder.

**Development** (hot reload):

```bat
:: terminal 1
cd llm-backend
set DEV_ORIGIN=http://localhost:5173
.venv\Scripts\python -m app.main

:: terminal 2
cd llm-frontend
pnpm dev
```

Then open http://localhost:5173.

## Configuration

Copy `llm-backend/.env.example` to `llm-backend/.env`. Every value is optional:

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `%APPDATA%\LocalLLMStudio` | Database, chat_logs, backups, voice models, logs |
| `PORT` | `8765` | If busy, a free port is used and written to `DATA_DIR\runtime.json` |
| `HOST_ALLOWLIST` | empty | Extra provider hosts besides localhost |
| `DEV_ORIGIN` | empty | Vite dev server origin (development only) |
| `WHISPER_MODEL` | `large-v3` | Speech recognition size (Phase 2) |

Only one instance can run at a time (lock file `DATA_DIR\app.lock`). `GET /api/health` returns
`{ok, version, port}` so a launcher can wait for the backend.

## Moving to another PC

This project is developed on one PC and run on another. Nothing machine-specific is stored in the
code. On the target PC: install the prerequisites, run the Install steps, then `llm-backend\start.bat`.
To keep your chats, copy the whole `DATA_DIR` folder (default `%APPDATA%\LocalLLMStudio`) while
the app is stopped.

## Checks

```bat
cd llm-backend
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .

cd ..\llm-frontend
pnpm typecheck
pnpm lint        :: eslint + i18n:check
pnpm test
```

## Adding a UI language

1. Add `llm-frontend/src/locales/<code>.json` with the same keys as `en.json`.
2. Add the code to `LANGUAGES` in `llm-frontend/src/i18n.ts`, to the `resources` there, and to
   `TARGETS` in `llm-frontend/scripts/i18n-check.mjs`.
3. Allow the code in `CHOICES["ui.language"]` in `llm-backend/app/routers/settings.py`.
4. Run `pnpm i18n:check`.

Lao and Thai strings are AI-drafted and not yet reviewed; Settings marks them as "Draft translation".
The review workflow is built in Phase 3.

## Troubleshooting

- **Port in use**: the app picks a free port and logs it; see `DATA_DIR\runtime.json`.
- **"Already running"**: another instance holds `DATA_DIR\app.lock`. Close it first.
- **Hidden-window mode shows nothing**: check `DATA_DIR\app.log`.
- **SQLite trigram unavailable** (SQLite older than 3.34): install a newer Python from python.org.
- **Ollama 0.40.0 on Windows: "untrusted mount point"** when running a model. Ollama 0.40 stores
  manifests as symbolic links (`manifests-v2`), and Windows refused to follow them on the
  development PC, both on C: and E:. `ollama list` stays empty. Not caused by this app. Options:
  use LM Studio, or install Ollama 0.35.1 from GitHub Releases. Not reported upstream as of
  2026-10-07.
- **Reasoning models (e.g. Gemma 4) show "Thinking…" for a while** before the answer: the model
  reasons first. The reasoning text is not shown or saved; tokens/sec counts it.
- **Embedding models do not appear in the model list**: they cannot chat, so they are hidden.
