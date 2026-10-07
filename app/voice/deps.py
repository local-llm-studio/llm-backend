import importlib.util
import os

from ..errors import AppError

# The command shown when the voice extra is missing. The desktop app sets VOICE_INSTALL_COMMAND
# to the pip command for its own bundled Python.
INSTALL_COMMAND = os.environ.get("VOICE_INSTALL_COMMAND") or 'pip install -e ".[voice]"'


def missing(*modules: str) -> str | None:
    """First module that is not installed, or None."""
    for name in modules:
        if importlib.util.find_spec(name) is None:
            return name
    return None


def require(*modules: str) -> None:
    name = missing(*modules)
    if name:
        raise AppError("VOICE_EXTRA_MISSING", 501, module=name, command=INSTALL_COMMAND)


STT_MODULES = ("faster_whisper",)
TTS_MODULES = ("transformers", "torch", "numpy")
DOWNLOAD_MODULES = ("huggingface_hub",)
