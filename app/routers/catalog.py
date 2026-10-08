"""Models page catalog: recommended models, Hugging Face search (on request), download."""

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from ..errors import AppError
from ..providers import get_provider
from ..services import catalog as service
from .deps import SessionDep

router = APIRouter()


def _transport(request: Request):
    return getattr(request.app.state, "catalog_transport", None)  # tests inject a mock


@router.get("/api/catalog")
async def recommended(provider: str, session: SessionDep) -> dict:
    """The recommended list for one provider, with an "installed" mark (best effort)."""
    if provider not in service.RECOMMENDED:
        raise AppError("UNKNOWN_PROVIDER", provider=provider)
    try:
        installed = [m.name for m in await get_provider(provider, session).list_models()]
        reachable = True
    except AppError:
        installed, reachable = [], False
    models = service.mark_installed(provider, service.RECOMMENDED[provider], installed)
    return {"models": models, "quantization": service.DEFAULT_QUANT, "reachable": reachable}


@router.get("/api/catalog/search")
def search(q: str, request: Request) -> list[dict]:
    """Searches Hugging Face (sends only the search words), when the user presses Search."""
    return service.search(q, _transport(request))


@router.get("/api/catalog/files")
def files(repo: str, request: Request) -> dict:
    return service.files(repo, _transport(request))


class CatalogDownload(BaseModel):
    provider: str
    # A Hugging Face repo (+ quantization), or an Ollama library name from the recommended list.
    repo: str | None = Field(default=None, max_length=200)
    model: str | None = Field(default=None, max_length=200)
    quantization: str = Field(default=service.DEFAULT_QUANT, max_length=20)


@router.post("/api/catalog/download")
async def download(body: CatalogDownload, request: Request, session: SessionDep) -> dict:
    provider = get_provider(body.provider, session)
    if not provider.capabilities().can_pull:
        # LM Studio before 0.4.0 has no download API.
        await provider.list_models()
        if not provider.capabilities().can_pull:
            raise AppError("NOT_SUPPORTED", provider=body.provider, action="pull")
    if body.model:
        known = {e.get("model") for e in service.RECOMMENDED.get(body.provider, [])}
        if body.model not in known:
            raise AppError("INVALID_MODEL_NAME")
        model, quant = body.model, None
    elif body.repo:
        model, quant = service.provider_model(body.provider, body.repo, body.quantization)
    else:
        raise AppError("INVALID_MODEL_NAME")
    return request.app.state.pulls.start(provider, model, quant).to_dict()
