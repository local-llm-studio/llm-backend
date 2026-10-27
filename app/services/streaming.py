"""Streams a reply from a provider as Server-Sent Events and saves it as it arrives.

The assistant message is created with status 'streaming' before the first token. Text is
written to the database in batches, and the final status is one of complete / stopped /
error. If the app dies mid-reply, startup marks the row 'interrupted' (see db.py).
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator

from sqlalchemy import Engine
from sqlmodel import Session

from ..errors import AppError
from ..models import Chat, Message, now
from ..providers.base import ChatEvent, ChatParams, Provider
from .repetition import repeating_tail, trimmed
from .think_split import ThinkSplitter

log = logging.getLogger(__name__)

FLUSH_CHARS = 200
FLUSH_SECONDS = 0.25
LOOP_CHECK_CHARS = 64  # the answer is checked for a loop after this many new characters

# assistant message id -> event set by POST /api/messages/{id}/stop
_stops: dict[str, asyncio.Event] = {}


def request_stop(message_id: str) -> bool:
    event = _stops.get(message_id)
    if event:
        event.set()
    return event is not None


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class _Stopped(Exception):
    pass


class _Looping(Exception):
    """The answer repeats the same piece at its end (repetition.py): stop the model there."""

    def __init__(self, period: int):
        super().__init__(period)
        self.period = period


class Thinking:
    """The model's reasoning for one reply: its text, and the time from the first to the last
    piece. Saved with the message for the user to read; never put back into the history."""

    def __init__(self) -> None:
        self.text = ""
        self._first: float | None = None
        self._last: float | None = None

    def add(self, piece: str) -> None:
        t = time.monotonic()
        if self._first is None:
            self._first = t
        self._last = t
        self.text += piece

    def fields(self) -> dict:
        if not self.text:
            return {}
        ms = int(((self._last or 0) - (self._first or 0)) * 1000)
        return {"reasoning": self.text, "reasoning_ms": ms}


async def _next_or_stop(agen: AsyncIterator[ChatEvent], stop: asyncio.Event) -> ChatEvent:
    """Next provider event, or _Stopped as soon as Stop is pressed (even while waiting for a token)."""
    nxt = asyncio.ensure_future(agen.__anext__())
    stopper = asyncio.ensure_future(stop.wait())
    try:
        await asyncio.wait({nxt, stopper}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Also runs when the client disconnects: the pending read must finish cancelling
        # before the generator can be closed.
        stopper.cancel()
        if not nxt.done():
            nxt.cancel()
            await asyncio.wait({nxt})
    if nxt.cancelled():
        raise _Stopped
    return nxt.result()


def _save(engine: Engine, message_id: str, **fields) -> None:
    with Session(engine) as s:
        msg = s.get(Message, message_id)
        if msg is None:  # chat deleted while streaming
            return
        for k, v in fields.items():
            setattr(msg, k, v)
        if "status" in fields:
            chat = s.get(Chat, msg.chat_id)
            if chat:
                chat.updated_at = now()
                s.add(chat)
        s.add(msg)
        s.commit()


async def stream_reply(
    engine: Engine,
    provider: Provider,
    model: str,
    history: list[dict],
    params: ChatParams,
    assistant_id: str,
    start_payload: dict,
    on_finish=None,
    prefix: str = "",
) -> AsyncIterator[str]:
    """`prefix`: the text already in the message ("Continue"); new text is added after it."""
    stop = asyncio.Event()
    _stops[assistant_id] = stop
    started = time.monotonic()
    first_token_at: float | None = None
    thinking = Thinking()
    content = prefix
    unsaved = 0
    unchecked = 0  # answer characters since the last loop check
    last_flush = started
    status, error, usage = "complete", None, ChatEvent()
    # <think>…</think> written into the answer itself goes to the thinking (not when continuing)
    splitter = ThinkSplitter(answer_started=bool(prefix))

    def take(kind: str, piece: str) -> str:
        """Add a piece of thinking or answer; save now and then. Returns the SSE event."""
        nonlocal content, unsaved, last_flush, unchecked
        if kind == "reasoning":
            thinking.add(piece)
        else:
            content += piece
            unchecked += len(piece)
            if unchecked >= LOOP_CHECK_CHARS:
                unchecked = 0
                period = repeating_tail(content)
                if period:
                    raise _Looping(period)
        unsaved += len(piece)
        if unsaved >= FLUSH_CHARS or time.monotonic() - last_flush >= FLUSH_SECONDS:
            _save(engine, assistant_id, content=content, **thinking.fields())
            unsaved, last_flush = 0, time.monotonic()
        return sse("thinking", {"text": piece}) if kind == "reasoning" else sse("delta", {"text": piece})

    yield sse("start", start_payload)
    agen = provider.stream_chat(model, history, params)
    try:
        while True:
            try:
                ev = await _next_or_stop(agen, stop)
            except StopAsyncIteration:
                for kind, piece in splitter.finish():
                    yield take(kind, piece)
                break
            if ev.done:
                usage = ev
                continue
            if first_token_at is None:
                first_token_at = time.monotonic()
            if ev.reasoning:
                yield take("reasoning", ev.reasoning)
                continue
            for kind, piece in splitter.feed(ev.text):
                yield take(kind, piece)
    except _Stopped:
        status = "stopped"
    except _Looping as e:
        # kept: the answer up to the loop and one copy of the repeated piece; shown as stopped
        content = trimmed(content, e.period)
        status, error = "stopped", AppError("REPLY_REPEATING", period=e.period)
    except AppError as e:
        status, error = "error", e
    except asyncio.CancelledError:
        # The client disconnected (closed the tab or aborted the request): keep what we have.
        status = "stopped"
        _finish(engine, assistant_id, content, status, None, usage, started, first_token_at, on_finish, thinking)
        raise
    except Exception as e:  # unexpected provider output; never leave the row 'streaming'
        log.exception("Streaming failed")
        status, error = "error", AppError("STREAM_FAILED", 500, detail=str(e)[:300])
    finally:
        _stops.pop(assistant_id, None)
        await agen.aclose()

    result = _finish(engine, assistant_id, content, status, error, usage, started, first_token_at, on_finish, thinking)
    if error and status == "error":
        yield sse("error", {**error.body()["error"], "message": result})
    else:
        yield sse("done", {"message": result})


def _finish(
    engine,
    assistant_id,
    content,
    status,
    error,
    usage,
    started,
    first_token_at,
    on_finish,
    thinking: Thinking | None = None,
) -> dict:
    duration_ms = int((time.monotonic() - started) * 1000)
    tps = usage.tokens_per_sec
    if tps is None and usage.completion_tokens and first_token_at:
        gen_seconds = time.monotonic() - first_token_at
        tps = usage.completion_tokens / gen_seconds if gen_seconds > 0 else None
    thought = thinking.fields() if thinking else {}
    if status == "complete" and not content.strip() and thought.get("reasoning", "").strip():
        # The whole reply came as "reasoning" and no answer: LM Studio treats a model whose chat
        # template supports thinking (e.g. one fine-tuned from a Thinking base) as thinking and puts
        # everything into reasoning_content when the model never closes the block (content
        # "", the answer in reasoning_content). That text is the answer.
        content, thought = thought["reasoning"].strip(), {"reasoning": None, "reasoning_ms": None}
    fields = {
        "content": content,
        "status": status,
        "duration_ms": duration_ms,
        "tokens_per_sec": round(tps, 1) if tps else None,
        "error_code": error.code if error else None,
        "error_params_json": json.dumps(error.params, ensure_ascii=False, default=str)
        if error and error.params
        else None,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "first_token_ms": int((first_token_at - started) * 1000) if first_token_at else None,
        "load_ms": usage.extra.get("load_ms"),
        **thought,
    }
    _save(engine, assistant_id, **fields)
    if on_finish:
        on_finish()
    return {"id": assistant_id, **fields}
