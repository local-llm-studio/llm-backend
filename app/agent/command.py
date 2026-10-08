"""run_command (T3, docs/AGENT_THREAT_MODEL.md T-7, T-8). Importing this module registers it.

Off unless Settings → Agent mode → "Run commands" is on, and every call asks. The program runs
without a shell, from an argument list; the dialog shows the exact command line and working
folder. A timeout (default 30 s, at most 120 s), an output cap, and Stop kill the whole process
tree. The denylist below is only a last safety net; the confirmation is the real control.
"""

import asyncio
import os
import re
import shutil
import subprocess
import sys

import psutil

from ..errors import AppError
from .builtin import PATH, _resolve
from .tools import Tool, ToolContext, register

DEFAULT_TIMEOUT = 30
MAX_TIMEOUT = 120
MAX_OUTPUT = 20_000
SHELLS = {"powershell", "powershell.exe", "pwsh", "pwsh.exe"}

# Obviously dangerous commands. Matched on the whole lower-cased command line.
DENYLIST = [
    (r"\bformat(\.com)?\s+[a-z]:", "format"),
    (r"\bformat-volume\b|\bclear-disk\b|\binitialize-disk\b", "format"),
    (r"\bdiskpart\b", "diskpart"),
    (r"\bbcdedit\b|\bbootrec\b", "boot"),
    (r"\breg(\.exe)?\s+(add|delete|import|load|restore|copy|save|unload)\b|\bregedit\b", "registry"),
    (r"\b(set|new|remove)-itemproperty\b.*\bhk(lm|cu|cr|u|cc)\b|\bhk(lm|cu):", "registry"),
    (r"\bshutdown(\.exe)?\b|\b(restart|stop)-computer\b", "shutdown"),
    (r"\bvssadmin\b|\bwmic\b.*\bshadowcopy\b|\bwbadmin\b", "backups"),
    (r"\bcipher(\.exe)?\s+/w\b", "wipe"),
    (r"\btakeown\b|\bicacls\b|\bcacls\b|\bset-acl\b", "permissions"),
    (r"\bnet(\.exe)?\s+(user|localgroup|share)\b", "accounts"),
    (r"\brunas\b|-verb\s+runas\b|\bstart-process\b.*\brunas\b", "elevation"),
    (r"\bset-executionpolicy\b|\bschtasks\b.*\s/create\b|\bsc(\.exe)?\s+(create|delete|config)\b", "system"),
    (r"\b(mimikatz|procdump|lsass)\b|\bcmdkey\b|\bvaultcmd\b", "credentials"),
    (r"\b(rd|rmdir)\b.*\s/s\b.*\b[a-z]:\\?\s*(\"|$)", "drive_delete"),
    (r"\bdel\b.*\s/s\b.*\b[a-z]:\\?\*?\s*(\"|$)", "drive_delete"),
    (r"\bremove-item\b.*-r(ecurse)?\b.*\b[a-z]:\\?\*?\s*(['\"]|$)", "drive_delete"),
    (r"\brm\s+-[a-z]*r[a-z]*f?\s+/\s*$", "drive_delete"),
    # Data leaving the machine is web_fetch's job, shown as such; not a side door here.
    (r"\b(invoke-webrequest|invoke-restmethod|iwr|irm|curl|wget|bitsadmin|certutil\b.*-urlcache)\b", "network"),
    (r"\b(ftp|tftp|scp|sftp|ssh)(\.exe)?\s", "network"),
]
_DENY = [(re.compile(p, re.IGNORECASE), why) for p, why in DENYLIST]


def check_denylist(line: str) -> None:
    for pattern, why in _DENY:
        if pattern.search(line):
            raise AppError("COMMAND_DENIED", reason=why)


def _argv(args: dict) -> list[str]:
    program = args["program"].strip()
    if not program or any(c in program for c in "\r\n\x00"):
        raise AppError("INVALID_TOOL_ARGS", field="program", reason="invalid")
    found = shutil.which(program)
    if not found:
        raise AppError("PROGRAM_NOT_FOUND", program=program[:200])
    argv = [found]
    if os.path.basename(found).lower() in SHELLS:
        argv += ["-NoProfile", "-NonInteractive"]
    return argv + list(args["args"])


def _preview(args: dict, ctx: ToolContext) -> dict:
    cwd = _resolve(ctx, args["cwd"])
    if not os.path.isdir(cwd):
        raise AppError("NOT_A_FOLDER", path=cwd)
    argv = _argv(args)
    line = subprocess.list2cmdline(argv)
    check_denylist(line)
    return {"command": line, "cwd": cwd, "timeout_seconds": args["timeout_seconds"]}


def kill_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = parent.children(recursive=True) + [parent]
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=5)


async def _read_capped(stream: asyncio.StreamReader) -> tuple[bytes, bool]:
    """Up to MAX_OUTPUT bytes; the rest is read and dropped so the program never blocks."""
    kept, cut = bytearray(), False
    while chunk := await stream.read(65536):
        room = MAX_OUTPUT - len(kept)
        if room > 0:
            kept += chunk[:room]
        if len(chunk) > room:
            cut = True
    return bytes(kept), cut


async def _run(args: dict, ctx: ToolContext) -> str:
    p = _preview(args, ctx)
    if ctx.approved_preview is not None and p != ctx.approved_preview:
        raise AppError("CHANGED_SINCE_APPROVAL")
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    proc = await asyncio.create_subprocess_exec(
        *_argv(args),
        cwd=p["cwd"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=flags,
    )
    try:
        output, cut = await asyncio.wait_for(_read_capped(proc.stdout), p["timeout_seconds"])
        code = await asyncio.wait_for(proc.wait(), 5)
    except TimeoutError:
        await asyncio.to_thread(kill_tree, proc.pid)
        raise AppError("COMMAND_TIMEOUT", seconds=p["timeout_seconds"]) from None
    except asyncio.CancelledError:  # Stop, the kill switch, or the client went away
        await asyncio.shield(asyncio.to_thread(kill_tree, proc.pid))
        raise
    text = output.decode("utf-8", errors="replace")
    if cut:
        text += f"\n[output cut at {MAX_OUTPUT} bytes]"
    return f"Exit code {code}\n{text}"


register(
    Tool(
        "run_command",
        "T3",
        "Run one program with arguments in a folder inside the user's allowed folders, without a shell. "
        "The user must approve every command. `program` is a program name or path (e.g. git, python); "
        "`args` is the list of its arguments.",
        {
            "type": "object",
            "properties": {
                "program": {"type": "string", "maxLength": 260},
                "args": {"type": "array", "items": {"type": "string", "maxLength": 2000}, "maxItems": 50},
                "cwd": PATH,
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TIMEOUT,
                    "default": DEFAULT_TIMEOUT,
                },
            },
            "required": ["program", "args", "cwd"],
            "additionalProperties": False,
        },
        run=_run,
        preview=_preview,
        timeout=MAX_TIMEOUT + 10,  # the command's own timeout comes first
        enabled=lambda cfg: cfg.run_command,
    )
)
