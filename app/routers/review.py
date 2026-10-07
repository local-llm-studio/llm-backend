"""Answer review: ratings, corrected answers, and the training-data (JSONL) export."""

from datetime import date
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlmodel import col, select

from ..errors import AppError
from ..models import Chat, Correction, Message, now
from ..services import chat_tree
from ..services import corrections as service
from .deps import SessionDep

router = APIRouter()

Kind = Literal["wrong_answer", "wrong_translation", "other"]
TEXT_MAX = 100_000
LIST_LIMIT = 500


class RatingBody(BaseModel):
    rating: Literal[-1, 1] | None


class NewCorrection(BaseModel):
    message_id: str | None = None  # from a chat answer; otherwise `question` is required
    question: str | None = Field(default=None, max_length=TEXT_MAX)
    corrected_answer: str = Field(min_length=1, max_length=TEXT_MAX)
    kind: Kind = "wrong_answer"
    note: str = Field(default="", max_length=2000)


class CorrectionPatch(BaseModel):
    question: str | None = Field(default=None, min_length=1, max_length=TEXT_MAX)
    corrected_answer: str | None = Field(default=None, min_length=1, max_length=TEXT_MAX)
    kind: Kind | None = None
    note: str | None = Field(default=None, max_length=2000)
    enabled: bool | None = None


class DatasetBody(BaseModel):
    sources: list[Literal["corrections", "thumbs_up", "all_chats"]] = Field(min_length=1, max_length=3)
    date_from: date | None = None
    date_to: date | None = None
    redact: bool = True
    include_system: bool = False


def _assistant(session, message_id: str) -> Message:
    msg = chat_tree.get_message(session, message_id)
    if msg.role != "assistant":
        raise AppError("NOT_AN_ANSWER", message_id=message_id)
    return msg


def _get(session, correction_id: str) -> Correction:
    c = session.get(Correction, correction_id)
    if c is None:
        raise AppError("CORRECTION_NOT_FOUND", 404, correction_id=correction_id)
    return c


def _with_title(session, c: Correction) -> dict:
    chat = session.get(Chat, c.chat_id) if c.chat_id else None
    return service.to_dict(c, chat.title if chat else None)


@router.put("/api/messages/{message_id}/rating")
def set_rating(message_id: str, body: RatingBody, session: SessionDep) -> dict:
    msg = _assistant(session, message_id)
    msg.rating = body.rating
    session.add(msg)
    session.commit()
    session.refresh(msg)
    return chat_tree.message_dict(msg, session)


@router.get("/api/review/queue")
def review_queue(session: SessionDep) -> list[dict]:
    """Answers rated bad that have no correction yet, newest first."""
    corrected = select(Correction.message_id).where(col(Correction.message_id).is_not(None))
    rows = session.exec(
        select(Message, Chat)
        .join(Chat, Chat.id == Message.chat_id)  # type: ignore[arg-type]
        .where(Message.role == "assistant", Message.rating == -1, col(Message.id).not_in(corrected))
        .order_by(col(Message.created_at).desc())
        .limit(LIST_LIMIT)
    )
    out = []
    for msg, chat in rows:
        parent = session.get(Message, msg.parent_id) if msg.parent_id else None
        out.append(
            {
                "message": chat_tree.message_dict(msg),
                "question": parent.content if parent else "",
                "chat_id": chat.id,
                "chat_title": chat.title,
            }
        )
    return out


@router.get("/api/corrections")
def list_corrections(session: SessionDep, q: str = "", kind: Kind | None = None) -> list[dict]:
    query = select(Correction).order_by(col(Correction.updated_at).desc()).limit(LIST_LIMIT)
    if kind:
        query = query.where(Correction.kind == kind)
    q = " ".join(q.split())[:200]
    if q:
        like = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        query = query.where(
            col(Correction.question).like(like, escape="\\")
            | col(Correction.corrected_answer).like(like, escape="\\")
            | col(Correction.note).like(like, escape="\\")
        )
    return [_with_title(session, c) for c in session.exec(query)]


@router.post("/api/corrections")
def save_correction(body: NewCorrection, session: SessionDep) -> dict:
    """Create a correction. For a chat answer that already has one, it is updated instead."""
    if body.message_id:
        msg = _assistant(session, body.message_id)
        parent = session.get(Message, msg.parent_id) if msg.parent_id else None
        c = service.for_message(session, msg.id) or Correction(
            message_id=msg.id,
            chat_id=msg.chat_id,
            question=parent.content if parent else "",
            original_answer=msg.content,
            corrected_answer=body.corrected_answer,
            model=msg.model,
            provider=msg.provider,
        )
        if body.question and body.question.strip():
            c.question = body.question
        if msg.rating is None:  # correcting an answer means it was wrong
            msg.rating = -1
            session.add(msg)
    else:
        if not body.question or not body.question.strip():
            raise AppError("QUESTION_REQUIRED")
        c = Correction(question=body.question, corrected_answer=body.corrected_answer)
    if not c.question.strip():
        raise AppError("QUESTION_REQUIRED")
    c.corrected_answer = body.corrected_answer
    c.kind = body.kind
    c.note = body.note
    c.updated_at = now()
    session.add(c)
    session.commit()
    session.refresh(c)
    return _with_title(session, c)


@router.patch("/api/corrections/{correction_id}")
def update_correction(correction_id: str, patch: CorrectionPatch, session: SessionDep) -> dict:
    c = _get(session, correction_id)
    for key, value in patch.model_dump(exclude_unset=True).items():
        if value is None:
            raise AppError("INVALID_PARAM", key=key)
        setattr(c, key, value)
    c.updated_at = now()
    session.add(c)
    session.commit()
    session.refresh(c)
    return _with_title(session, c)


@router.delete("/api/corrections/{correction_id}")
def delete_correction(correction_id: str, session: SessionDep) -> dict:
    session.delete(_get(session, correction_id))
    session.commit()
    return {"deleted": correction_id}


@router.post("/api/dataset/export")
def export_dataset(body: DatasetBody, session: SessionDep) -> dict:
    if body.date_from and body.date_to and body.date_from > body.date_to:
        raise AppError("INVALID_DATE_RANGE")
    text, count = service.dataset(
        session, list(body.sources), body.date_from, body.date_to, body.redact, body.include_system
    )
    return {"filename": "local-llm-studio-dataset.jsonl", "mime": "application/jsonl", "content": text, "count": count}
