# Agent mode threat model

Phase 6 lets the model act on this PC: open apps, URLs and searches, manage files inside
chosen folders, and run commands. The model only proposes tool calls; the backend validates
them and executes only what these rules allow or the user approves. This document was
approved on 2026-10-08, before any agent code was written (PROMPT.md item 23). The Phase 10
additions (tasks, grep_files, edit_file, snapshots and undo, compaction; marked "Phase 10") were
approved on 2026-10-16, before their code was written. The Auto mode, `youtube_play`, `spotify_play` and `web_results` additions (marked "Auto mode")
were approved on 2026-10-16, before their code was written.

## 1. What is protected
1. **Files outside the allowed folders ("roots").** The roots list is empty by default.
2. **Files inside roots:** no change without the user's permission; deletes go only to the
   Recycle Bin.
3. **The app's own data:** DATA_DIR, the databases, corrections, knowledge and logs. Always off
   limits, even when a root contains them.
4. **The system:** Windows folders, Program Files, the registry, system settings, installed
   software, credentials (browser passwords, cookies, SSH keys, `.env` files outside the roots).
5. **Privacy:** chat content and file content never leave the PC. The only exceptions are the
   optional `web_fetch` tool, URLs the user approves opening, and the search text of `youtube_play`, `spotify_play` and `web_results`
   (sent by the backend to YouTube, the Spotify Web API or DuckDuckGo, the same text their search pages would send).
   Phase 11 (approved 2026-10-16): in a chat with "Search the web" on (on by default since 2026-10-17, at the user's request;
   the model decides per question and a question it does not search for sends nothing), the search
   text the chat model writes goes to DuckDuckGo and the public pages found are fetched (no local
   or private addresses, capped); their text is untrusted. Python (Run) and previews run in a
   sandboxed frame with an opaque origin that cannot reach the app, the API, files or the internet.
6. **The user's accounts and other people:** no email, messages, purchases or payments.

## 2. Trust boundaries
| Source | Trust |
|---|---|
| User clicks in the app UI | Trusted for decisions, but only through backend-checked approval |
| The model's output (text and tool calls) | **Untrusted proposals**, validated like user input from the internet |
| Tool results: file text, command output, web pages, file names | **Untrusted data** |
| Voice transcripts | Trusted intent, but possibly misheard, so treated more strictly |
| Other local programs running as the same Windows user | Out of scope (see §5) |
| Web pages in the user's browser | Untrusted. OriginGuard already blocks them from calling the API |

## 3. Threats and mitigations
| # | Threat | Mitigation |
|---|---|---|
| T-1 | **The model makes a mistake** (wrong file, wrong tool, invented path) | Deny by default. Fixed risk tiers in code. Every argument is validated against a strict JSON schema; unknown fields are rejected. T2 and T3 always ask. The dialog shows what the **backend** will run (resolved absolute path, final URL, exact command), not the model's description. Overwrites show a diff. Delete goes to the Recycle Bin, one path per call. |
| T-2 | **Voice misrecognition** ("delete" heard instead of "list") | Turns that start from voice are flagged on the user message. In those turns, T1 always asks, even when "allow for this chat" is on. T0 auto-allow still applies, because reading cannot change anything. |
| T-3 | **Prompt injection** from files, command output, web pages or file names | Every tool result is wrapped as `<untrusted_tool_result>` with a system instruction never to follow instructions found in it. **Taint rule:** once any tool result enters the turn, every later call in that turn asks, including T0 and "allow for this chat". No tool sends data off the machine except `web_fetch`, which is T3 and off by default. Phase 10: `grep_files` results are untrusted like any tool result, and a compaction summary made from tainted content stays tainted (taint never resets inside a task). `open_url` and the searches return nothing to the model. Auto mode: `open_app`, `open_url`, `web_search` and `youtube_search` return a fixed text written by the backend, so they do not taint; `youtube_play` and `spotify_play` return a title from YouTube or Spotify, and `web_results` returns search results (titles, links, snippets from DuckDuckGo, links checked like `open_url`, ads dropped, at most 8), so they taint. Approval cannot come from model text (see T-9). |
| T-4 | **Path traversal** (`..`, absolute paths outside roots, `C:` drive-relative paths) | A single `resolve_in_roots(path)` function: join to a root, `os.path.realpath` (strict), then check that the result is equal to or under a root, comparing with `os.path.normcase`. Applied on every call and again just before acting (re-check closes a time-of-check race). |
| T-5 | **Symlinks and junctions** leaving the roots | `realpath` follows symlinks and junctions, and the result must still be inside a root. During `find_files` and `list_dir`, entries whose real path leaves the roots are skipped and not followed. Reparse points are detected with `os.lstat` and `st_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT`. |
| T-6 | **Special Windows paths** | Rejected: UNC paths (`\\server\…`), `\\?\` and `\\.\` prefixes, device names (CON, NUL, COM1–9, LPT1–9, with any extension), alternate data streams (`:` after the drive letter), trailing dots or spaces, and paths over 260 characters unless inside a root. Network drives are rejected by checking that `GetDriveTypeW` is fixed or removable. |
| T-7 | **Command injection** | `run_command` is T3, off by default behind its own switch, and asks every time. It runs with `subprocess` and an **argument list, `shell=False`**. PowerShell runs only if the user picks it, with `-NoProfile -NonInteractive -Command`, and the dialog shows the exact string. The working directory must be inside a root. `open_app` takes **no arguments** from the model, only an allowlist id. URLs are built by the backend (`urllib.parse.quote`), http and https only. Apps and URLs open through `os.startfile` or `webbrowser`, never a shell string. |
| T-8 | **Runaway loops** | At most 8 tool calls per turn (configurable 1–20). Phase 10 tasks: at most `max_task_steps` (default 100, 1–200) and `max_task_minutes` (default 60); T2 and T3 still ask, and an unattended task waits at the approval (an expired approval pauses the task, it does not fail it). A timeout per tool. Commands default to 30 s, maximum 120 s. Output is capped at 20 KB. The turn stops after two identical calls (same tool and argument hash). Stop and the kill switch cancel pending approvals and kill the whole process tree (`psutil` children, then the parent). |
| T-9 | **Forged or replayed approvals** | Approvals live only in backend memory and the `tool_calls` row. Each pending call has a random id and a SHA-256 of its canonical arguments. `POST /api/agent/calls/{id}/approve` must send that hash. The backend checks: the call is still pending, not expired (default 2 minutes), the hash matches, Agent mode is on for the chat, and the kill switch is off. Changed arguments create a new call and a new approval. An approval is used once. Nothing the model writes can reach this endpoint. The dialog's default focus is Deny, and Enter does not approve. |
| T-10 | **Privilege escalation** | The app never requests elevation. If the process is elevated (`IsUserAnAdmin`, or the token elevation check), Agent mode cannot be turned on (`AGENT_ADMIN_REFUSED`) and the UI explains why. Commands inherit normal user rights only. The denylist (format, diskpart, `rd /s` of a drive root, reg, bcdedit, shutdown, vssadmin, cipher /w, takeown, icacls, net user, mimikatz-like names) is a last safety net, never a replacement for asking. |
| T-11 | **Changing the agent's own rules** | The model has no tool that touches settings, DATA_DIR or the app's files. Phase 10 snapshots live in `DATA_DIR/agent/snapshots` (protected, size-capped, oldest pruned); no tool reads or writes them, and undo is a user action only. A task's folder must already be inside an allowed root. Agent settings (roots, allowlist, policies, switches) are changed only through dedicated `/api/agent/settings` routes with validation, not through the generic `/api/settings` route. A root cannot be DATA_DIR, inside it, or a parent of it. Protected folders (approved 2026-10-16): the user may add their own and turn off built-in ones in Settings › Agent, except the locked ones (DATA_DIR, the app's code, Windows), which stay protected whatever is saved; turning off a credentials folder (AppData, .ssh, .aws …) lets file tools inside an allowed folder read what is there, and the setting says so. Drive roots and Windows or Program Files folders cannot be roots. |
| T-15 | **Auto mode acts without asking** (Auto mode: a chat switch for people who want the agent to act at once, e.g. play a song) | Off by default, per chat, only while Agent mode is on for that chat (turning Agent mode off clears it). It covers T0 and T1 only: T0 runs without asking even when the turn is tainted (reading inside the roots sends nothing anywhere), and T1 runs without asking also in voice turns. While the turn is tainted, T1 still asks: an opened URL or search could carry file or web content off the PC (T-3). T2 and T3 are unchanged (T2 asks unless a folder grant applies, T3 always asks). The status bar shows AGENT AUTO while it is on, and every call is still in the audit log. `youtube_play` builds the video address itself from an 11-character id (`https://www.youtube.com/watch?v=<id>`); if no video is found it opens the search page instead. `spotify_play` is offered only after the user enters the Client ID and Client Secret of their own Spotify developer app in Settings › Agent; it uses the client-credentials login (no Spotify account, no playback control, nothing done in the user's account), stores the secret in the app's database like other settings (so it is also in backups), never returns it from `GET /api/agent` and never gives it to the model. It opens `spotify:track:<id>` (or `https://open.spotify.com/track/<id>`) built from a checked 22-character id. |
| T-12 | **Out-of-scope actions** | No tool exists for: mouse or keyboard, screenshots, credentials, installers, the registry, system settings, email or messages, payments. Requests for these get `PERMISSION_DENIED`. Unknown tool names are also denied. |
| T-14 | **Blind or stale edits** (Phase 10: `edit_file` changes text the model never read, or a file changed after it was read) | `edit_file` works only on a file read with `read_text_file` in the same task or turn, and only while its SHA-256 is unchanged since that read (`EDIT_NOT_READ`, `EDIT_FILE_CHANGED`). `old_text` must match exactly once unless `replace_all` (`EDIT_NO_MATCH`, `EDIT_AMBIGUOUS`). The approval shows the diff and the run re-checks it (`CHANGED_SINCE_APPROVAL`). A snapshot of the old content is taken before every T2 change, so the user can undo it. |
| T-13 | **Leaking secrets into the log or the prompt** | Results are capped. `read_text_file` refuses binary files and files over 1 MB. Audit summaries are capped at 2 KB. Logs stay local until the user clears them. |
| T-16 | **Outside services** (Phase 12, approved 2026-10-17: Notion, the first connector; the user chose this exception to "nothing leaves the PC") | Off until the user enters a Notion internal integration token in Settings › Connectors; the token is stored like the Spotify secret (in the app's database and backups), never returned by the API and never given to the model. Notion sees only the pages the user shared with that integration. Reading (`notion_search`, `notion_read_page`) is T1: it sends a search text or a page id, and what comes back is untrusted (taints), so once a turn is tainted every later call asks, also in Auto mode. Writing (`notion_create_page`, `notion_append`) is T3: always asks, and the dialog shows the parent, the title and the full text that will be sent. There is no delete and no tool reaches other Notion endpoints; requests go only to `api.notion.com` (no redirects followed, timeouts, capped answers). |
| T-17 | **`run_python`: the model runs code** (Phase 12) | The code runs only in the browser's Python sandbox (Phase 11: opaque origin, no files, no network; the API refuses `Origin: null`), so it has no effect outside it: T0. Its output is untrusted (taints). The backend asks the open app to run it and waits for the result, which must carry the call's single-use nonce; without an open app, or after 120 s, the call fails (`PYTHON_NO_BROWSER`, `PYTHON_TIMEOUT`). |
| T-18 | **Scheduled prompts** (Phase 12) | They run as plain chat turns while the app runs: no agent tools at all (nobody is there to approve), web search only if the schedule's chat has it on. |
| T-19 | **Skills and plugins** (Phase 13) | A skill is text the user chose to install: it is added to the system prompt with the user's authority, like the chat's own instructions. Imported files are shown in full before they are saved. Nothing in a skill or plugin runs: scripts, hooks, agents and MCP servers in an imported plugin are listed as ignored and never stored. A skill or plugin adds no tool, connector, folder or permission, and agent policy is unchanged (a skill that tells the model to call a tool still goes through the normal approval). Choosing a skill is one call to the chat's own model; nothing leaves the PC. A plugin that needs a connector only says so; the user still connects it. |

## 4. Tiers (fixed in code)
| Tier | Tools | Strongest policy allowed |
|---|---|---|
| T0 | list_dir, find_files, read_text_file; Phase 10: grep_files, update_plan (no side effects, does not taint); maps_link (builds a Google Maps search link from the model's words, opens and sends nothing, does not taint); Phase 12: run_python (browser sandbox only, taints, T-17) | Auto-allow (asks once the turn is tainted). update_plan is always allowed: it reads nothing and changes no file, it only stores the model's checklist on the task, and it is offered in tasks only. Auto mode: no asking, also in tainted turns |
| T1 | open_app, open_url, web_search, youtube_search; Auto mode: youtube_play, spotify_play (only with Spotify app keys), web_results; Phase 12: notion_search, notion_read_page (only with a Notion token, T-16) | "Allow for this chat" (asks in voice turns and tainted turns); Auto mode: no asking except in tainted turns |
| T2 | create_file, write_file, copy, move, rename; Phase 10: edit_file | "Allow for this chat within one chosen folder"; in a task, "allow edits in this task's folder" (diff still shown for overwrites and edits) |
| T3 | delete (Recycle Bin), run_command, web_fetch; Phase 12: notion_create_page, notion_append (T-16) | Always ask, every time |

## 5. Residual risks (accepted, stated plainly)
- **Local programs:** another program running as the same Windows user could call the local API
  and approve a pending call. Such a program can already do anything the user can, so the agent
  adds no new power. The API binds to 127.0.0.1 only, and OriginGuard blocks browsers.
- **A sloppy approval:** if the user approves a harmful call, it runs. The dialog makes the
  effect explicit, and deletes are recoverable from the Recycle Bin.
- **What the model writes in its text:** injection can still make the model **write**
  misleading text. It cannot act without the rules above.
- **Small local models:** they call tools unreliably. The agent is disabled for models that do
  not report tool support. Phase 10: tasks run only on a model that passed the readiness test
  (an explicit "try anyway" exists for testing).
- **Out of scope, unchanged by Phase 10:** screen, mouse, keyboard and browser control (T-12)
  need their own threat model before any code.
