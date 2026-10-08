import importlib.util
import os

from ..errors import AppError

# The desktop app sets TRANSLATE_INSTALL_COMMAND to the pip command for its bundled Python.
INSTALL_COMMAND = os.environ.get("TRANSLATE_INSTALL_COMMAND") or 'pip install -e ".[translate]"'
MODULES = ("ctranslate2", "sentencepiece", "huggingface_hub")


def missing() -> str | None:
    for name in MODULES:
        if importlib.util.find_spec(name) is None:
            return name
    return None


def require() -> None:
    name = missing()
    if name:
        raise AppError("TRANSLATE_EXTRA_MISSING", 501, module=name, command=INSTALL_COMMAND)
