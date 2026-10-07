import asyncio
from dataclasses import asdict

from fastapi import APIRouter

from ..errors import AppError
from ..providers import PROVIDERS, get_provider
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
    provider = get_provider(name, session)
    if not provider.capabilities().can_list_loaded:
        raise AppError("NOT_SUPPORTED", provider=name, action="list_loaded")
    return await provider.list_loaded()
