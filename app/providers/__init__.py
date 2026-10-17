from sqlmodel import Session

from ..errors import AppError
from .base import Provider
from .lmstudio import LMStudioProvider
from .ollama import OllamaProvider

PROVIDERS: dict[str, type[Provider]] = {"ollama": OllamaProvider, "lmstudio": LMStudioProvider}


def get_provider(name: str | None, session: Session) -> Provider:
    """Build a provider from the base URL saved in Settings (the only URLs the backend calls)."""
    from ..routers.settings import read_all

    if name not in PROVIDERS:
        raise AppError("UNKNOWN_PROVIDER", provider=name or "")
    values = read_all(session)
    provider = PROVIDERS[name](values[f"providers.{name}.base_url"])
    if name == "ollama":
        provider.keep_alive = values["providers.ollama.keep_alive"]  # type: ignore[attr-defined]
    return provider
