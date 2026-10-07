# Local LLM Studio

A private chat app for local LLMs (Ollama and LM Studio) that runs entirely on your Windows PC.
Every chat is saved locally. No chat content or system information leaves the machine.

Status: **Phase 2 (voice and system info)** built, waiting for review. Phase 1 (core) is done.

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

Optional extras (the core app runs without them, and the UI shows the install command when needed):

```bat
cd llm-backend
.venv\Scripts\python -m pip install -e ".[voice]"   :: speech recognition and Lao read-aloud
```

## Voice (the `voice` extra)

- **Speech recognition** uses faster-whisper. Choose the size in Settings > Voice (tiny, base, small,
  medium, large-v3; the default comes from `WHISPER_MODEL`). Bigger sizes are more accurate but
  slower, and they need more memory.
- **Models download only when you press Download** (Settings > Voice, or the banner shown when you
  press Speak). They come from Hugging Face (`Systran/faster-whisper-<size>`,
  `facebook/mms-tts-lao`) and go into `DATA_DIR\models`. Nothing else is sent, and Hugging Face
  telemetry is switched off. The free disk space is checked first.
- **Lao always gets an explicit language code** when you pick Lao, Thai or English. "Auto" lets
  Whisper guess, and it often confuses Lao and Thai.
- **Read aloud**: Lao uses Meta MMS-TTS on the CPU. Thai and English use the Windows voices
  through the browser, preferring voices installed on the PC.
- **Unload after idle** frees the Whisper and TTS memory (and VRAM) after 5, 15 or 60 minutes.
- **GPU and CPU**: speech recognition tries the NVIDIA GPU first (CUDA, `int8_float16`). It uses
  the CPU (`int8`) instead when there is no NVIDIA GPU, when too little VRAM is free next to the
  chat model, or when CUDA fails, either at load time or while running. The VRAM needed is checked
  against a rough estimate per size, then the real amount is measured after loading. Settings >
  Voice and the status bar show which device is in use and why.

### CUDA libraries for faster-whisper

faster-whisper runs on CTranslate2. According to the faster-whisper documentation, GPU use needs
**cuBLAS for CUDA 12** and **cuDNN 9 for CUDA 12** on the PATH. These are not part of the NVIDIA
driver. One way to get them is to install them with pip into the venv:

```bat
.venv\Scripts\python -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

Check the faster-whisper README for the current advice before installing. Without these
libraries, speech recognition still works on the CPU, and the UI says "Voice: CPU".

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
- **GPU fallback ("Voice: CPU")**: Settings > Voice shows the reason.
  - "No NVIDIA GPU": the CPU is used; nothing to fix.
  - "Not enough free VRAM": unload the chat model, or pick a smaller recognition size.
  - "The GPU could not run speech recognition": usually missing cuBLAS/cuDNN (see above), or a GPU
    that the installed CTranslate2 does not support yet. For a new GPU such as the RTX 50 series
    (Blackwell), upgrade to a CTranslate2/faster-whisper release that lists support for it.
    Until then, CPU mode works.
  - `DATA_DIRpp.log` (hidden-window mode) or the console shows the exact error.
- **No Thai voice installed**: reading Thai aloud uses Windows voices. Add one in Windows Settings >
  Time & language > Speech (or Language & region > Thai > Speech), then restart the app window.
- **"The Lao voice needs the uroman package"**: run `.venv\Scripts\python -m pip install uroman`,
  then restart.
- **Embedding models do not appear in the model list**: they cannot chat, so they are hidden.
