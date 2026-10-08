# Local LLM Studio

A private chat app for local LLMs (Ollama and LM Studio) that runs entirely on your Windows PC.
Every chat is saved locally. No chat content or system information leaves the machine.

Status: **Phase 2 (voice and system info)** built, waiting for review. Phase 1 (core) is done.

## Layout of the app

The header switches between two **modes**, and holds the Settings gear and (while Agent mode is
allowed) the Agent badge:

- **Chat** (Alt+1): conversations, and what chats use: Memory, Knowledge, Review answers,
  Models.
- **Create & Train** (Alt+2): Overview (this computer's GPU, VRAM, RAM and disk), **My AI**,
  Compare, Evaluate models, Usage stats. Training is not built yet.
- The app comes back to the last mode and page after a restart.
- **Settings** (one page, in tabs): General, Providers, Voice, System, Agent (with the Activity
  log), Data and backup, Updates and about.

Where everything lives and why: `../INFORMATION_ARCHITECTURE.md`; which code is reusable core
and which is this app: `docs/ARCHITECTURE.md`.

## What works (Phase 1)

- Chat with Ollama or LM Studio, chosen per chat, with streaming replies, Stop, tokens/sec,
  and clear errors (provider not reachable, model not installed, reply interrupted).
- Per chat: system prompt (new chats inherit the last one), temperature, max tokens, context length
  (Ollama only; LM Studio sets it when the model is loaded) and a context meter that warns at 80%.
- Markdown and code blocks with Copy; Regenerate; Edit and resend; a version switcher (2/3).
- Chat list: pin, rename, tags, delete; full-text search, including Thai and Lao substrings.
- Every chat is saved to SQLite and, unless switched off in Settings, to `DATA_DIR\chat_logs\`
  as `.json` + `.md` (same format as the old logger).
- Export one chat (JSON/Markdown) or all chats (JSON); import this app's JSON, Markdown or Share
  HTML files, or the old logger's JSON, without duplicates. Markdown and HTML keep only the
  version that was exported, and HTML is turned back into Markdown text.
- Share a chat as a self-contained HTML page or Markdown file, with optional best-effort hiding of
  emails, phone numbers and Thai ID numbers. **The hiding is not guaranteed: check the file before
  you send it.** PDF is not offered: it would need heavy extra software; print the HTML page to PDF
  from a browser instead.
- UI in English, Lao and Thai (Lao and Thai are AI-drafted), theme follows system or light/dark.

## Phase 4 features

- **Models** (Chat mode): list installed models with size and whether they are loaded; download a
  model through Ollama or LM Studio with a progress bar and a low-disk warning; unload a model
  from memory; delete (Ollama only: LM Studio has no delete API). The free space shown is for the
  provider's model folder (`OLLAMA_MODELS`, or LM Studio's "downloadsFolder").
- **Branch** under any message: a new chat with the conversation up to that point.
- **Compare models** (Create & Train): one prompt to 2-3 models, run one after another, answers side by
  side with time and tok/s, 👍/👎, and **Continue as chat**. Warns when the models together are
  larger than the GPU's VRAM.
- **Chat titles**: after the first reply the model names the chat (Settings > Chats). A name you
  set yourself is never changed.
- **Long chats**: when a chat reaches 75% of its context window (known for Ollama with a context
  length set in the chat, and for LM Studio), older messages are summarized and the newest 6 are
  sent in full. There is also a **Summarize older messages** button in the chat panel.
- **Export for training** (Review page): JSONL from corrected answers, answers rated 👍, or every
  chat, with a date range and best-effort redaction.

**Models to download** (Models page): a checked list of models that fit a normal PC (Qwen3,
Gemma 4/3, Typhoon for Thai, SEA-LION, Granite, Llama 3.2, Phi-4 mini, and the BGE-M3 / Nomic
embedding models for Knowledge), each one click to download, with its size, license and what it
can do. **Search** looks up other GGUF models on Hugging Face and lets you pick the file size. All
of them are Hugging Face GGUF repositories, so both providers can fetch them (LM Studio: link plus
quantization; Ollama: `hf.co/<repo>:<quant>`). Searching sends only the typed words to
huggingface.co, and only when you press Search.

## Knowledge (the `rag` extra, Phase 5)

Ask questions about your own documents. Install the extra (the Knowledge page shows the same
command when it is missing), then restart the app:

```bat
.venv\Scripts\python -m pip install -e ".[rag]"
```

1. Download an **embedding model** in Ollama or LM Studio (Models page). A multilingual model
   such as bge-m3 is a good start; how well it handles Lao depends on the model, so check it with
   the search box on the Knowledge page.
2. On the **Knowledge** page choose the provider and embedding model, then add PDF, Word (.docx),
   .txt or .md files (up to 50 MB each). Scanned PDFs without a text layer have no text to index.
3. In a chat, switch on **Use my documents** (right panel). The parts that match each question go
   into the prompt, and the answer lists them under **Sources**.

How it works: text is split into ~1,000-character parts (character-based, so Lao and Thai work
without word splitting), embedded by the local provider and stored with
[sqlite-vec](https://github.com/asg017/sqlite-vec) in `DATA_DIR\knowledge\vectors.db`; the
uploaded files are kept in `DATA_DIR\knowledge\files`. sqlite-vec was chosen over ChromaDB
because it is one small package with no server and no telemetry, and keeps everything in local
SQLite files. Changing the embedding model needs **Index all again** (the page offers it).
Document text is given to the model as quoted reference text with an instruction not to follow
instructions inside it; this lowers, but cannot remove, the risk of a document steering the model.

## Agent mode (Phase 6)

The model can act on this PC: list, find and read files, open your apps, web pages and searches,
change files, and (if you switch it on) run commands. **Read
[docs/AGENT_THREAT_MODEL.md](docs/AGENT_THREAT_MODEL.md) first**: it lists what is protected and
how. In short:

- Everything is **off by default**. Turn on **Settings → Agent mode → Allow Agent mode**, add
  **allowed folders** (file tools work only inside them), and the apps it may open. Then switch on
  **Agent mode** in a chat (right panel); the status bar shows **AGENT**. Switching the master
  switch off stops everything at once.
- The model only **proposes**. The backend checks every call against fixed risk tiers (T0 read,
  T1 open, T2 change files, T3 delete / commands) and your settings, and shows a **confirmation
  dialog** with exactly what will run: resolved paths, the full URL, a diff for overwrites, the
  command line and its folder. Deny has the focus and Enter never approves; an approval is bound
  to the exact arguments and expires after 2 minutes. T3 always asks.
- Text from files, tools and documents is **untrusted**: once any of it is in a reply, every
  further action in that reply asks, even ones you set to run without asking. Requests made by
  voice ask for T1 actions too.
- Delete only moves to the **Recycle Bin** and needs the small `agent` extra:
  `.venv\Scripts\python -m pip install -e ".[agent]"`.
- **Run commands** has its own switch: no shell, an allowed folder as working folder, at most
  2 minutes, output capped, Stop kills the whole process tree. A built-in denylist (format,
  diskpart, registry, shutdown, …) is only a last safety net.
- Windows, Program Files, ProgramData, AppData, `.ssh` and similar folders, and this app's own
  data and code, are always off limits. If the app runs as **Administrator**, Agent mode refuses
  to turn on.
- **Settings > Agent > Activity** lists every call (who decided, result, time) with filters and
  JSONL export; it is kept until you clear it.
- Tool use works only with models made for it: LM Studio models marked "trained for tool use"
  (e.g. `google/gemma-4-e2b`), Ollama models whose `/api/show` lists `tools`. For other models the
  switch explains why it is off. Small local models make mistakes; that is why everything asks.

## Daily-use features (Phase 7)

- **Usage stats** (chart icon): replies, tokens, average tok/s and time per model and per day,
  from what the chats already store. CSV export; "Clear stats" forgets times and token counts
  only.
- **Backup** (Settings > Backup): one zip with a consistent snapshot of the database (chats,
  settings including Agent rules, memories, evaluations) and optionally `chat_logs`,
  Knowledge documents and attachments. Never models. Daily or weekly backups to a folder you
  choose, keeping the newest N. **Restore** shows a preview first, backs up the current data,
  runs `PRAGMA integrity_check`, refuses a backup from a newer version and migrates an older one.
  No password protection (by choice: keep the zip somewhere safe).
- **My AI** (your own models, PHASE9.md): **Create AI** asks for a name and how the model is
  made: *learn from a downloaded model* (fine-tune a model you have in Ollama or LM Studio),
  *learn with a teacher AI* (another model or one of your AIs helps make the data), or *from zero*
  (experiments only on a normal PC; cannot chat until trained). Each AI gets its own folder
  (default: LM Studio's models folder + `my-ai/<name-id>/`, with `ai.json`, `datasets/`,
  `training/`, `versions/`; changeable on the page), and every saved change is a new version. The
  base model and the teacher only help to train: an AI answers in chat only with its own trained
  model, never through its base model, so an AI that is not trained yet cannot chat. In chat, the
  provider **My AI** lists your AIs; while one is chosen its settings are locked (edit them in
  My AI) and the chat keeps the version it started with.
- **Training** (scripts, run outside the app for now; guide: `docs/TRAINING_EXPERIMENT.md`):
  `training/setup_env.ps1` makes a separate `.venv-train` (CUDA PyTorch + Unsloth);
  `training.doctor` checks the GPU, CUDA, bf16, VRAM, disk and libraries; `training.prepare`
  cleans, de-duplicates and splits a dataset (evaluation items excluded); `training.train_sft`
  runs QLoRA with Unsloth + TRL (JSON progress, checkpoints, STOP file, resume, measured VRAM and
  time); `training.export` writes a GGUF into the AI's folder (LM Studio layout) and can
  `ollama create` it. **My AI > Train** shows the commands for that AI and registers an exported
  run after checking its SHA-256 and that Ollama has the model. An AI can never turn on Agent
  mode beyond Settings; an imported AI starts as a draft with Agent mode off. Training is not
  built yet.
- **Long-term memory**: facts are saved only by you. A model may *suggest* one (a "Remember
  this?" card under the answer: Accept, Edit or Reject); passwords, keys and ID numbers trigger
  a warning first (best effort). Enabled facts go into chats that have **Use memory** on, within
  a token budget. Suggestions by the model are off by default (Memory page), because they add a
  note to every prompt and small models rarely use them.
- **Attachments** (📎 or drop on the composer): images go only to models that can see them (LM
  Studio "vision", Ollama `/api/show`); otherwise the composer says why. PDF, Word, text and code
  files are read into the message as untrusted text (PDF/Word need the `rag` extra). Files are
  stored once in `DATA_DIR\attachments`. Share leaves images out by default and can strip
  EXIF/GPS.
- **Evaluate models** (flask icon): your own prompt sets in Lao, Thai and English, run against
  several models one after another (each unloaded before the next). **Your rating is the
  score**; automatic checks (contains, regex, exact) and an optional LLM judge are hints only.
  Runs over time and CSV export.
- **Lao pivot translation** (`translate` extra, chat panel): a Lao question goes to the model in
  English or Thai and the answer comes back in Lao; both texts are kept (toggle under the
  message). Model: [MADLAD-400-3B-MT](https://huggingface.co/google/madlad400-3b-mt),
  **Apache-2.0**, as an int8 CTranslate2 conversion (`Nextcloud-AI/madlad400-3b-mt-ct2-int8`,
  pinned revision, about 3.0 GB), downloaded only when you press Download. Mistakes add up
  across the steps: run the same evaluation set directly and through the pivot to decide.
  NLLB-200 was not used because its license (CC-BY-NC) forbids commercial use.
- **Hands-free voice**: turns itself off after 5/10/30 minutes without speech (default 10), a
  mic indicator in the status bar whenever the mic is open, and optional **Talk over replies**
  (barge-in; off by default because speakers can trigger it). No wake word: openWakeWord's
  pre-trained models are CC BY-NC-SA (non-commercial) and English only.
- **Updates** (Settings > Updates): off by default. When on, checks the release feed (GitHub
  Releases of the download page) sending only the version number, shows the notes, downloads on
  request, checks SHA-256 against the release's `SHA256SUMS`, and never installs by itself: the
  desktop app backs up first and opens the installer.

## Review answers (teach the model your corrections)

Local models do not learn from chats on their own. The **Review answers** page (✓ icon in the left
rail) collects what you fix:

1. Under any answer, press 👍 or 👎, or **Correct the answer** to write the right answer and pick
   the problem (wrong answer, wrong translation, other).
2. Answers marked 👎 wait on the Review page under **To correct** until you correct them or mark
   them **Not wrong**.
3. **Corrected answers** lists every correction: search, edit, switch off, or add one by hand.
4. In each chat (right panel) **Use corrected answers** is on by default: when a new question is
   similar to a corrected one, up to 3 corrections go into the system prompt, and the answer shows
   "Used N corrections". This works with any model and costs some context.
5. **Export for training** saves a JSONL file (one `{"messages": [...]}` per line) from the
   corrections and/or the answers rated 👍, for fine-tuning tools such as Unsloth. Hiding emails,
   phone numbers and ID numbers is best effort only: check the file before using or sharing it.
   Fine-tuning itself happens outside this app.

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

## Adding UI strings or a UI language

**New strings** go into `llm-frontend/src/locales/en.json`, `lo.json` and `th.json` (draft Lao and
Thai), then:

```bat
cd llm-frontend
pnpm i18n:meta    :: adds context and priority entries for the new keys; adjust them by hand
pnpm i18n:check   :: fails if a key, placeholder, context or priority entry is missing
```

**A new language**:
1. Add `llm-frontend/src/locales/<code>.json` with the same keys as `en.json`.
2. Add the code to `LANGUAGES` and `resources` in `llm-frontend/src/i18n.ts`, and to `TARGETS` in
   `llm-frontend/scripts/i18n-lib.mjs`.
3. Allow the code in `CHOICES["ui.language"]` in `llm-backend/app/routers/settings.py`.
4. Run `pnpm i18n:check`.

## Translation review

Lao and Thai strings start as AI drafts. Settings shows "Draft translation" for a language until
every P1 string (main navigation, primary buttons, chat screen, errors) has been reviewed.

Files in `llm-frontend/src/locales/`:
- `context.en.json`: where each string appears, what kind of element it is, and a length hint.
  `i18n:check` warns when a translation is longer than 1.3 × the hint.
- `priority.json`: P1 (main screens), P2 (settings and dialogs), P3 (rarely seen).
- `glossary.json`: key terms with their Lao and Thai form and a mode. `translate` means a local
  word, `transliterate` means the English sound in local script, and `keep` means the English
  word as is (common for technical terms).
- `review-state.json`: what was reviewed, when, and a hash of the English text. A changed English
  text makes the string come back for review.

Workflow:

```bat
cd llm-frontend
pnpm i18n:review-export              :: writes TRANSLATION_REVIEW.lo.md and TRANSLATION_REVIEW.th.md
:: open the files, fill in Status (and Correct translation for FIX)
pnpm i18n:review-apply --dry-run     :: check without writing
pnpm i18n:review-apply               :: apply; prints OK/FIX/UNSURE/unreviewed per priority
pnpm build                           :: so the app picks up the new translations and badge
```

The export contains the glossary first, then only strings that are not reviewed yet, are
`UNSURE`, or whose English changed since review, sorted P1 → P3. One example row per status:

| Priority | Key | Context | English | Current translation | Status | Correct translation | Notes |
|---|---|---|---|---|---|---|---|
| P1 | nav.chat | Left icon rail · button · max 20 | Chat | ແຊັດ | OK |  |  |
| P1 | composer.send | Chat page, message box · button · max 20 | Send | ສົ່ງ | FIX | ສົ່ງຂໍ້ຄວາມ |  |
| P2 | settings.theme | Settings page · button · max 20 | Theme | ທີມ | UNSURE |  | ທີມ or ຮູບແບບ? |
| P2 | settings.title | Settings page · heading · max 40 | Settings | ການຕັ້ງຄ່າ |  |  |  |

- `OK`: correct as it is.
- `FIX`: replaced by the correction. The correction must keep every `{{placeholder}}` exactly.
- `UNSURE`: recorded, and the row comes back in the next export with its notes.
- empty: not reviewed.

The apply step changes nothing when any row is wrong. That includes a status other than these
four, a `FIX` without a correction, a correction with different placeholders, and an unknown or
duplicated key. It lists every problem with its line number.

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
  - `DATA_DIR\app.log` (hidden-window mode) or the console shows the exact error.
- **No Thai voice installed**: reading Thai aloud uses Windows voices. Add one in Windows Settings >
  Time & language > Speech (or Language & region > Thai > Speech), then restart the app window.
- **"The Lao voice needs the uroman package"**: run `.venv\Scripts\python -m pip install uroman`,
  then restart.
- **Embedding models do not appear in the model list**: they cannot chat, so they are hidden.
