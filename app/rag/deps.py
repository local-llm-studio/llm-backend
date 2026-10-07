import importlib.util
import os

from ..errors import AppError

# The command shown when the rag extra is missing. The desktop app sets RAG_INSTALL_COMMAND to the
# pip command for its own bundled Python.
INSTALL_COMMAND = os.environ.get("RAG_INSTALL_COMMAND") or 'pip install -e ".[rag]"'
MODULES = ("sqlite_vec", "pypdf", "defusedxml")


def missing() -> str | None:
    """First module of the extra that is not installed, or None."""
    for name in MODULES:
        if importlib.util.find_spec(name) is None:
            return name
    return None


def require() -> None:
    name = missing()
    if name:
        raise AppError("RAG_EXTRA_MISSING", 501, module=name, command=INSTALL_COMMAND)
