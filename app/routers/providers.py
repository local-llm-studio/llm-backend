import asyncio
from dataclasses import asdict

from fastapi import APIRouter, Request
from pydantic import BaseModel

from ..providers import PROVIDERS, get_provider
from ..services.pulls import check_model_name
from .deps import SessionDep

router = APIRouter()


@router.get("/api/providers")
async def list_providers(session: SessionDep) -> list[dict]:
    providers = [get_provider(name, session) for name in PROVIDERS]
    reachable = await asyncio.gather(*(p.ping() for p in providers))
    return [
        {"name": p.name, "base_url": p.base_url, "reachable": ok, "capabilities": asdict(p.capabilities())}
        for p, ok in zip(providers, reachable, strict=True)
    ]


@router.get("/api/providers/{name}/models")
async def list_models(name: str, session: SessionDep) -> list[dict]:
    return [asdict(m) for m in await get_provider(name, session).list_models()]


@router.get("/api/providers/{name}/loaded")
async def list_loaded(name: str, session: SessionDep) -> list[str]:
    # Providers raise NOT_SUPPORTED themselves (LM Studio only knows after asking the server).
    return await get_provider(name, session).list_loaded()


class ModelBody(BaseModel):
    model: str


@router.post("/api/providers/{name}/pull")
async def pull(name: str, body: ModelBody, request: Request, session: SessionDep) -> dict:
    """Start a download in the provider; progress is read from GET /api/pulls."""
    provider = get_provider(name, session)
    return request.app.state.pulls.start(provider, check_model_name(body.model)).to_dict()


@router.get("/api/pulls")
def list_pulls(request: Request) -> list[dict]:
    return request.app.state.pulls.list()


@router.delete("/api/pulls/{job_id}")
async def remove_pull(job_id: str, request: Request) -> dict:
    return request.app.state.pulls.remove(job_id)


@router.post("/api/providers/{name}/models/delete")
async def delete_model(name: str, body: ModelBody, session: SessionDep) -> dict:
    model = check_model_name(body.model)
    await get_provider(name, session).delete_model(model)
    return {"deleted": model}


@router.post("/api/providers/{name}/unload")
async def unload(name: str, body: ModelBody, session: SessionDep) -> dict:
    model = check_model_name(body.model)
    await get_provider(name, session).unload(model)
    return {"unloaded": model}


@router.get("/api/providers/{name}/embedding-models")
async def list_embedding_models(name: str, session: SessionDep) -> list[dict]:
    return [asdict(m) for m in await get_provider(name, session).list_embedding_models()]
