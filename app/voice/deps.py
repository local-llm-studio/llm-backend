import importlib.util

from ..errors import AppError

INSTALL_COMMAND = 'pip install -e ".[voice]"'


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
