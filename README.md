# Local LLM Studio

A private chat app for local LLMs (Ollama and LM Studio) that runs entirely on your Windows PC.
Every chat is saved locally. No chat content or system information leaves the machine.

- **Chat** (Alt+1): conversations, and what chats use: Memory, Knowledge (your documents),
  Review answers, Models.
- **Create & Train** (Alt+2): Overview (this PC's GPU, VRAM, RAM, disk), My AI (your own models
  to train), Compare, Evaluate models, Usage stats.
- **Settings**: General, Providers, Voice, System, Agent (with its Activity log), Data and
  backup, Updates and about.

More: what each feature does, `docs/FEATURES.md`; Agent safety, `docs/AGENT_THREAT_MODEL.md`;
training, `docs/TRAINING_EXPERIMENT.md`; code layout, `docs/ARCHITECTURE.md`; translations,
`docs/TRANSLATIONS.md`; where things live in the UI, `../INFORMATION_ARCHITECTURE.md`.

## Set up a new PC (step by step)

Nothing machine-specific is stored in the code. Do the steps in order; 1-4 are enough to chat.

1. **Install the tools**
   - Python **3.11** from python.org (not the Microsoft Store one: it redirects `%APPDATA%`).
   - Node.js **22.13+** and pnpm: `npm install -g pnpm@10.29.2`.
   - Git, and **LM Studio** and/or **Ollama**.
   - For an NVIDIA GPU: an up-to-date driver.
2. **Get the code**: `git clone` the repository (or copy the folder), then open a terminal in it.
3. **Backend**
   ```bat
   cd llm-backend
   py -3.11 -m venv .venv
   .venv\Scripts\python -m pip install -e ".[dev]"
   ```
   Optional extras (the app shows the same command when one is missing):
   `.[voice]` speech, `.[rag]` Knowledge and PDF/Word, `.[agent]` delete to Recycle Bin,
   `.[translate]` Lao pivot translation. Example: `.venv\Scripts\python -m pip install -e ".[voice,rag]"`.
4. **Frontend**
   ```bat
   cd ..\llm-frontend
   pnpm install
   pnpm build
   ```
   Then start with `llm-backend\start.bat` and open http://127.0.0.1:8765.
5. **Bring your data from the old PC** (optional). Stop the app on both PCs, then copy the data
   folder (default `%APPDATA%\LocalLLMStudio`; Settings > Data and backup shows where it is), or
   use **Backup** there and **Restore** on the new PC. Chat models (LM Studio / Ollama) are not in
   it; the speech models are in the data folder, but not in a backup zip.
6. **Check these settings on the new PC**: they hold paths or names of the old one.
   | Where | What to check |
   |---|---|
   | Settings > Providers | Ollama / LM Studio addresses (default `localhost`) |
   | Models page | download the chat models again (they are not in the data folder) |
   | Knowledge page | the embedding model must exist here too; else choose one and **Index all again** |
   | Settings > Agent | allowed folders and apps are full paths: fix them for this PC |
   | Settings > Data and backup | backup folder |
   | Create & Train > My AI | each AI's folder is a full path (e.g. `E:\Models\my-ai\...`): copy those folders too, to the same path, or the AI's data and trained versions are not found. The folder for new AIs can be changed there. |
   | Settings > Voice | without the old data folder, speech models download again (press Download) |
7. **GPU speech** (optional): `.venv\Scripts\python -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"`
   (without them speech runs on the CPU).
8. **Training** (optional, NVIDIA GPU): easiest in the app, **Create & Train > Overview > Get
   ready to train** (check the GPU, install the training environment, set up GGUF export; each
   with a button and its output on screen). Visual Studio Build Tools with *Desktop development
   with C++* must be installed by hand. The training environment and llama.cpp go into the
   **data folder** (`<DATA_DIR>\.venv-train`, `<DATA_DIR>\.llama.cpp`), shared by the web version
   and the desktop app and kept across app updates; an older install in `llm-backend` is still
   used and the checklist offers to move it. Or in a terminal:
   ```bat
   cd llm-backend
   powershell -ExecutionPolicy Bypass -File training\setup_env.ps1 -Python "py -3.11" -Cuda cu126 -Venv "E:\LLM\LocalLLMStudio\.venv-train"
   "E:\LLM\LocalLLMStudio\.venv-train\Scripts\python" -m training.doctor
   ```
   (with your data folder in place of `E:\LLM\LocalLLMStudio`).
   The doctor must say `"ready": true`. Pick `-Cuda` from https://pytorch.org/get-started/locally/.
   Next steps: `docs/TRAINING_EXPERIMENT.md`.

The desktop app (`../llm-desktop`) builds a Windows installer that bundles all of this instead.

## Run

- **Normal**: double-click `llm-backend\start.bat`, or `start-hidden.vbs` without a console window
  (to start at logon, put a shortcut to it in `shell:startup`).
  Open http://127.0.0.1:8765 (no DEV_ORIGIN needed: the backend serves the built frontend).
- **Development** (hot reload): double-click `llm-backend\dev.bat`. It opens the backend with
  `DEV_ORIGIN=http://localhost:5173` (only for that window) and `pnpm dev`, then
  http://localhost:5173. By hand: terminal 1 `cd llm-backend`, `set DEV_ORIGIN=http://localhost:5173`,
  `.venv\Scripts\python -m app.main`; terminal 2 `cd llm-frontend`, `pnpm dev`.
- A database update (migration) runs by itself at start, after a backup of the old file.
- **Restart** after updating the code or installing an extra: Settings > Updates and about >
  **Restart backend** (not while training runs). Started by `start.bat`, the new backend opens
  in a new console window; the desktop app restarts it itself. Training does not need a restart.

## Configuration

Optional, in `llm-backend\.env` (copy `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `%APPDATA%\LocalLLMStudio` | Database, chat_logs, backups, voice models, logs |
| `PORT` | `8765` | If busy, a free port is used and written to `DATA_DIR\runtime.json` |
| `HOST_ALLOWLIST` | empty | Extra provider hosts besides localhost |
| `DEV_ORIGIN` | empty | Vite dev server origin (development only) |
| `WHISPER_MODEL` | `large-v3` | Default speech recognition size |

Only one instance runs at a time (`DATA_DIR\app.lock`). `GET /api/health` returns `{ok, version, port}`.

## Checks

```bat
cd llm-backend
.venv\Scripts\python -m pytest -n auto
.venv\Scripts\python -m ruff check .

cd ..\llm-frontend
pnpm typecheck
pnpm lint        :: eslint + i18n:check
pnpm test        :: on a PC low on RAM: pnpm exec vitest run --maxWorkers=1
```

## Troubleshooting

- **Port in use**: the app picks a free port; see `DATA_DIR\runtime.json`.
- **"Already running"**: another instance holds `DATA_DIR\app.lock`. Close it first.
- **Hidden-window mode shows nothing**: check `DATA_DIR\app.log`.
- **Thai/Lao search does not work**: SQLite older than 3.34; install Python from python.org.
- **Ollama 0.40.0 on Windows, "untrusted mount point"**: Windows refused its symbolic-link
  manifests on the development PC. Use LM Studio, or Ollama 0.35.1.
- **"Voice: CPU"**: Settings > Voice shows why (no NVIDIA GPU, not enough free VRAM, or missing
  cuBLAS/cuDNN, see step 7).
- **No Thai voice for reading aloud**: add one in Windows Settings > Time & language > Speech.
- **"The Lao voice needs the uroman package"**: `.venv\Scripts\python -m pip install uroman`.
- **Training: out of memory**: unload chat models in LM Studio / Ollama first; then lower
  `max_seq_length` or `lora_r` in the run's `config.json`.
- **Red underlines in `training\*.py` in VS Code**: VS Code uses the app's `.venv`; pick
  `<DATA_DIR>\.venv-train\Scripts\python.exe` as the interpreter for those files.
