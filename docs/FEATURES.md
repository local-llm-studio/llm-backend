# Features in detail

What each part of Local LLM Studio does and how. Setup and running: `../README.md`.

## Chat (Phase 1)

- Chat with Ollama or LM Studio, chosen per chat, with streaming replies, Stop, tokens/sec,
  and clear errors (provider not reachable, model not installed, reply interrupted).
- Per chat: system prompt (new chats inherit the last one), temperature, max tokens, context length
  (Ollama only) and a context meter that warns at 80%.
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
- **Chat titles**: after the first reply the model names the chat (Settings > General). A name you
  set yourself is never changed.
- **Long chats**: when a chat reaches 75% of its context window (known for Ollama with a context
  length set in the chat, and for LM Studio), older messages are summarized and the newest 6 are
  sent in full.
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
[AGENT_THREAT_MODEL.md](AGENT_THREAT_MODEL.md) first**: it lists what is protected and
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

- **Usage stats** (Create & Train): replies, tokens, average tok/s and time per model and per day,
  from what the chats already store. CSV export; "Clear stats" forgets times and token counts
  only.
- **Backup** (Settings > Data and backup): one zip with a consistent snapshot of the database (chats,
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
- **Training** (My AI > Train; scripts in `training/`, guide `TRAINING_EXPERIMENT.md`):
  - *Training data* per AI in `datasets/source/`: **Add from Review answers** (corrected answers
    and answers rated good, redacted best effort) and **Use as training data** under a Compare
    answer (edit it first if needed; marked with the model that wrote it).
  - **Training data** page (Create & Train, also **View data** in My AI › Train), read only: the last split (train / val / test) and the source files, 25 rows
    a page read from disk as needed, search (Lao / Thai / English), "only rows with a problem",
    and each row's whole conversation. Problems are judged with `training/prepare.py`'s own
    rules (duplicate, not JSON, not a conversation, no final answer, too long), so a marked row
    is one prepare leaves out.
  - **Start from** (Train): a new run starts from the base model (new adapters), or from a
    finished run of the same base model, whose LoRA adapter it trains further (`init_adapter` in
    the run's config; same LoRA rank; the optimizer starts fresh). The run list shows "from run-N".
    The same data and settings from the base model give the same model file again (seed 3407).
  - *Evaluation set* per AI (Edit): its questions are never trained on (`--exclude`), and
    **Compare versions** runs it on the base model and the trained versions in Evaluate.
  - *Training job*: **Check this PC** (the doctor), then **Start training** runs doctor → prepare →
    QLoRA training (Unsloth + TRL) → GGUF export → register, one job at a time, as child processes
    of `.venv-train` (or the setting `training.python`). Live step, loss and VRAM; Stop saves a
    checkpoint; an interrupted run can be resumed; chat models can be unloaded first. A running
    job shows in the status bar in every mode.
  - The GGUF goes into the AI's folder (LM Studio layout), so LM Studio lists it; registering
    checks its SHA-256 and finds it in LM Studio (or Ollama). An AI answers in chat only with its
    trained model, never through its base model. An AI can never turn on Agent mode beyond
    Settings; an imported AI starts as a draft with Agent mode off.
- **Long-term memory**: facts are saved only by you. A model may *suggest* one (a "Remember
  this?" card under the answer: Accept, Edit or Reject); passwords, keys and ID numbers trigger
  a warning first (best effort). Enabled facts go into chats that have **Use memory** on, within
  a token budget. Suggestions by the model are off by default (Memory page), because they add a
  note to every prompt and small models rarely use them.
- **Attachments** (📎, drop on the composer, or Ctrl+V of a screenshot or copied files): images go only to models that can see them (LM
  Studio "vision", Ollama `/api/show`); otherwise the composer says why. PDF, Word, text and code
  files are read into the message as untrusted text (PDF/Word need the `rag` extra). Files are
  stored once in `DATA_DIR\attachments`. Share leaves images out by default and can strip
  EXIF/GPS.
- **Voices** (Create & Train, `VoiceStudio_1.md`): a voice belongs to a named person. Own voice:
  a confirmation; another person: date and a note or an attached consent file (no recording
  without it). Folders `DATA_DIR/voices/<id>/` (in a backup only when "Voice Studio" is ticked, off by default:
  for moving to another PC). Recording sessions store the
  microphone, sample rate and the audio processing requested (all off) and actually applied, room
  and distance notes, and warn when a session differs from earlier ones or the microphone changes.
  Takes are saved as uncompressed WAV (16-bit PCM, mono, the device's rate) and never overwritten;
  each is checked (clipping, too quiet, noise floor, edge silence, sudden noise, length; heuristics,
  flagged not refused), then accepted or rejected by you. Trimming is stored as points. An accepted
  take can be copied to `voice-lab/refs/` for the engine experiment (`VOICE_EXPERIMENT.md`).
  *Sentence lists* (`scripts/`, one sentence per line): sentences, reading time at a set speed
  (heuristic), distinct characters and tone marks (not phonetic coverage); a Lao list is read only
  when written by you or checked by a Lao reader; per sentence how often it was recorded/accepted.
  *Voice made from recordings* (V5): an accepted take becomes a reference voice for an engine
  (OmniVoice or SE-Bridge-TTS, each in its own environment under `voice-lab/`, run as
  `voice_lab.worker` and stopped when idle); its clip is hashed and checked before every use; Try
  speaks any sentence. *Listening test* (V6): held-out sentences (never a reference) spoken by the
  voice and by the current Lao voice, shuffled with a stored seed, names hidden until finished;
  listeners score 1-5 (understandable, natural, like the reference, pronunciation and tones) with
  notes; the summary gives means with n, exact agreement and says small samples prove little;
  approving makes the voice ready. *Reading* (V7): Settings › Voice chooses the voice per
  language among ready voices; read-aloud uses it, cached by a hash of text and voice, with the
  current voice as fallback (Thai/English: the system voice); never for a voice without consent.
  *Speech recognition hint* per take (Whisper, on demand, can be turned off per language): the heard
  text next to the transcript with differences marked, the model and language recorded; it never
  changes a take.
- **Evaluate models** (Create & Train): your own prompt sets in Lao, Thai and English, run against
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

Local models do not learn from chats on their own. The **Review answers** page (Chat mode) collects what you fix:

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
   Fine-tuning: see `TRAINING_EXPERIMENT.md`.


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
