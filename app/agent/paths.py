"""Path checks for agent tools (docs/AGENT_THREAT_MODEL.md T-4, T-5, T-6, T-11).

Every path a tool touches goes through resolve_in_roots(): the text is checked first (no UNC,
device names, streams, `..`, trailing dots or spaces, wildcards), then the real path (symlinks
and junctions followed) must be inside an allowed folder and outside the protected folders.
Tools call it again just before acting, so a link swapped in after the dialog is caught.
"""

import ctypes
import os
import sys
from pathlib import Path

from ..errors import AppError

MAX_PATH_CHARS = 1024
RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "CONIN$",
    "CONOUT$",
    "CLOCK$",
    *(f"COM{i}" for i in range(10)),
    *(f"LPT{i}" for i in range(10)),
    "COM¹",
    "COM²",
    "COM³",
    "LPT¹",
    "LPT²",
    "LPT³",
}
BAD_CHARS = set('<>"|?*')
DRIVE_REMOVABLE, DRIVE_FIXED = 2, 3
APP_CODE = Path(__file__).resolve().parents[2]  # llm-backend: the app may not edit itself


def deny(path: str, reason: str) -> AppError:
    return AppError("PATH_NOT_ALLOWED", 403, path=str(path)[:300], reason=reason)


def check_syntax(raw: str) -> str:
    """The path with forward slashes turned into backslashes, or PATH_NOT_ALLOWED."""
    if not isinstance(raw, str) or not raw.strip():
        raise deny(raw, "empty")
    if len(raw) > MAX_PATH_CHARS or any(ord(c) < 32 for c in raw):
        raise deny(raw, "invalid")
    p = raw.replace("/", "\\")
    if p.startswith("\\\\"):
        raise deny(raw, "unc")  # also \\?\ and \\.\ device paths
    has_drive = len(p) >= 2 and p[1] == ":"
    if has_drive and (not p[0].isascii() or not p[0].isalpha()):
        raise deny(raw, "invalid")
    if has_drive and (len(p) == 2 or p[2] != "\\"):
        raise deny(raw, "drive_relative")  # "C:foo" means "foo in C:'s current folder"
    if not has_drive and p.startswith("\\"):
        raise deny(raw, "drive_relative")  # "\foo" means "foo at the current drive's root"
    rest = p[2:] if has_drive else p
    if ":" in rest:
        raise deny(raw, "stream")  # alternate data stream
    for part in rest.split("\\"):
        if part in ("", "."):
            continue
        if part == "..":
            raise deny(raw, "parent")
        if part != part.rstrip(" ."):
            raise deny(raw, "trailing")
        if any(c in BAD_CHARS for c in part):
            raise deny(raw, "invalid")
        if part.split(".")[0].rstrip(" ").upper() in RESERVED:
            raise deny(raw, "device")
    return p


def is_within(path: str, folder: str) -> bool:
    a = os.path.normcase(os.path.normpath(path))
    b = os.path.normcase(os.path.normpath(folder)).rstrip("\\/")
    return a == b or a.startswith(b + os.sep)


def is_local_drive(real: str) -> bool:
    if sys.platform != "win32":
        return True
    drive = os.path.splitdrive(real)[0]
    if len(drive) != 2:
        return False
    return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") in (DRIVE_REMOVABLE, DRIVE_FIXED)


def protected_folders(data_dir: Path) -> list[str]:
    """Folders no tool may touch, even inside an allowed folder: the app's data and code,
    Windows and installed programs, and where browsers and tools keep credentials."""
    env = os.environ
    home = Path.home()
    folders = [
        data_dir,
        APP_CODE,
        *(env.get(k) for k in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "ProgramData")),
        home / "AppData",
        home / ".ssh",
        home / ".gnupg",
        home / ".aws",
        home / ".azure",
        home / ".config" / "gcloud",
        home / ".docker",
        home / ".kube",
    ]
    return sorted({os.path.realpath(str(f)) for f in folders if f})


def locked_folders(data_dir: Path) -> list[str]:
    """The built-in protected folders the user can never turn off: the app's data and code, and
    Windows itself (T-11)."""
    folders = [data_dir, APP_CODE, os.environ.get("SystemRoot")]
    return sorted({os.path.realpath(str(f)) for f in folders if f})


def _same(a: str, b: str) -> bool:
    return os.path.normcase(a) == os.path.normcase(b)


def effective_protected(builtin: list[str], cfg) -> list[str]:
    """What the tools refuse: the built-in folders minus those the user turned off, plus the
    user's own (Settings > Agent). Locked folders cannot be turned off (config.write refuses it)."""
    off = cfg.protected_off
    kept = [p for p in builtin if not any(_same(p, o) for o in off)]
    return kept + [p for p in cfg.protected_extra if not any(_same(p, k) for k in kept)]


def _real(path: str, strict: bool) -> str:
    try:
        return os.path.realpath(path, strict=strict)
    except OSError as e:
        raise AppError("PATH_NOT_FOUND", 404, path=path[:300]) from e


def resolve_in_roots(raw: str, roots: list[str], protected: list[str], must_exist: bool = True) -> str:
    """The real absolute path for `raw`, if it is inside an allowed folder; else PATH_NOT_ALLOWED.

    A relative path is taken as relative to the first allowed folder.
    """
    p = check_syntax(raw)
    if not roots:
        raise deny(raw, "no_roots")
    real_roots = [os.path.realpath(r) for r in roots]
    candidate = p if os.path.splitdrive(p)[0] else os.path.join(real_roots[0], p)
    real = _real(candidate, strict=must_exist)
    if real.startswith("\\\\"):
        raise deny(raw, "unc")  # a link that points to a network or device path
    if not any(is_within(real, r) for r in real_roots):
        raise deny(raw, "outside_roots")
    if any(is_within(real, f) for f in protected):
        raise deny(raw, "protected")
    if not is_local_drive(real):
        raise deny(raw, "network")
    return real


def check_root(raw: str, protected: list[str], data_dir: Path) -> str:
    """Validate a folder the user wants to allow (Settings → Agent). Returns its real path."""
    p = check_syntax(raw)
    if not os.path.splitdrive(p)[0]:
        raise deny(raw, "not_absolute")
    real = _real(p, strict=True)
    if not os.path.isdir(real):
        raise AppError("PATH_NOT_FOUND", 404, path=raw[:300])
    if real.startswith("\\\\"):
        raise deny(raw, "unc")
    if os.path.normcase(real) == os.path.normcase(os.path.splitdrive(real)[0] + "\\"):
        raise deny(raw, "drive_root")
    if any(is_within(real, f) for f in protected):
        raise deny(raw, "protected")
    # The app's own data or code, or a folder holding them, would hand those to the agent.
    own = [os.path.realpath(str(f)) for f in (data_dir, APP_CODE)]
    if any(is_within(f, real) or is_within(real, f) for f in own):
        raise deny(raw, "contains_app_data")
    if not is_local_drive(real):
        raise deny(raw, "network")
    return real
