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
def recommended() -> dict:
    return {"models": service.RECOMMENDED, "quantization": service.DEFAULT_QUANT}


@router.get("/api/catalog/search")
def search(q: str, request: Request) -> list[dict]:
    """Searches Hugging Face (sends only the search words), when the user presses Search."""
    return service.search(q, _transport(request))


@router.get("/api/catalog/files")
def files(repo: str, request: Request) -> dict:
    return service.files(repo, _transport(request))


class CatalogDownload(BaseModel):
    provider: str
    repo: str = Field(max_length=200)
    quantization: str = Field(default=service.DEFAULT_QUANT, max_length=20)


@router.post("/api/catalog/download")
async def download(body: CatalogDownload, request: Request, session: SessionDep) -> dict:
    provider = get_provider(body.provider, session)
    if not provider.capabilities().can_pull:
        # LM Studio before 0.4.0 has no download API.
        await provider.list_models()
        if not provider.capabilities().can_pull:
            raise AppError("NOT_SUPPORTED", provider=body.provider, action="pull")
    model, quant = service.provider_model(body.provider, body.repo, body.quantization)
    return request.app.state.pulls.start(provider, model, quant).to_dict()
