"""Voice Studio: voices, consent, and (V3) recording sessions and takes."""

import json
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlmodel import Session

from ..errors import AppError
from ..models import Voice, now
from ..services import voices as service
from .deps import SessionDep

router = APIRouter()

Lang = Literal["lo", "th", "en"]


class ConsentBody(BaseModel):
    kind: Literal["own", "other"]
    speaker_name: str = Field(min_length=1, max_length=120)
    confirmed: bool = False  # own voice
    date: str | None = Field(default=None, max_length=10)  # another person: YYYY-MM-DD
    note: str = Field(default="", max_length=2000)


class CreateBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    languages: list[Lang] = Field(min_length=1, max_length=3)
    consent: ConsentBody


class UpdateBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    languages: list[Lang] | None = Field(default=None, min_length=1, max_length=3)
    # "ready" needs an approved listening test (V6); "recording" is set by the first take
    status: Literal["draft", "archived"] | None = None


def _get(session: Session, voice_id: str) -> Voice:
    voice = session.get(Voice, voice_id)
    if voice is None:
        raise AppError("VOICE_NOT_FOUND", 404, voice_id=voice_id)
    return voice


def _dir(request: Request):
    return request.app.state.cfg.data_dir


@router.get("/api/voices")
def list_voices(request: Request, session: SessionDep) -> dict:
    data_dir = _dir(request)
    return {
        "root": str(service.root(data_dir)),
        "items": [service.to_dict(session, data_dir, v) for v in service.all_voices(session)],
    }


@router.post("/api/voices")
def create_voice(body: CreateBody, request: Request, session: SessionDep) -> dict:
    languages = list(dict.fromkeys(body.languages))
    voice = service.create(session, _dir(request), body.name.strip(), languages, body.consent.model_dump())
    return service.to_dict(session, _dir(request), voice)


@router.patch("/api/voices/{voice_id}")
def update_voice(voice_id: str, body: UpdateBody, request: Request, session: SessionDep) -> dict:
    voice = _get(session, voice_id)
    if body.name is not None:
        voice.name = body.name.strip()
    if body.languages is not None:
        voice.languages_json = json.dumps(list(dict.fromkeys(body.languages)))
    if body.status == "archived":
        voice.status = "archived"
    elif body.status == "draft" and voice.status == "archived":
        voice.status = "draft"
    voice.updated_at = now()
    session.add(voice)
    session.commit()
    service.write_files(session, _dir(request), voice)
    return service.to_dict(session, _dir(request), voice)


@router.post("/api/voices/{voice_id}/consent-file")
async def add_consent_file(voice_id: str, request: Request, session: SessionDep, name: str) -> dict:
    """A consent note or scan (PDF, PNG, JPG or TXT, up to 10 MB), stored in consent/."""
    voice = _get(session, voice_id)
    data = await request.body()
    service.add_consent_file(session, _dir(request), voice, name, data)
    return service.to_dict(session, _dir(request), voice)


@router.get("/api/voices/{voice_id}/delete-preview")
def delete_preview(voice_id: str, request: Request, session: SessionDep) -> dict:
    return service.folder_contents(_dir(request), _get(session, voice_id))


@router.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str, request: Request, session: SessionDep) -> dict:
    service.delete(session, _dir(request), _get(session, voice_id))
    return {"deleted": voice_id}
