"""Calls waiting for the user's decision (T-9). Kept only in memory: a restart drops them.

An approval must name the exact argument hash, arrive before the deadline and is used once.
Resolving happens on the event loop (async routes), never from a worker thread.
"""

import asyncio
import hmac
import time
from dataclasses import dataclass, field

from ..errors import AppError

APPROVAL_SECONDS = 120.0


@dataclass
class Decision:
    approved: bool = False
    remember: bool = False
    cancelled: bool = False  # Stop, the kill switch, or the chat's agent toggle turned off


@dataclass
class Pending:
    call_id: str
    chat_id: str
    message_id: str
    args_hash: str
    deadline: float  # time.monotonic()
    future: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())


class Approvals:
    def __init__(self) -> None:
        self._pending: dict[str, Pending] = {}

    def open(self, call_id: str, chat_id: str, message_id: str, args_hash: str, seconds: float) -> Pending:
        p = Pending(call_id, chat_id, message_id, args_hash, time.monotonic() + seconds)
        self._pending[call_id] = p
        return p

    def get(self, call_id: str) -> Pending:
        p = self._pending.get(call_id)
        if p is None or p.future.done():
            raise AppError("APPROVAL_NOT_FOUND", 404, call_id=call_id)
        if time.monotonic() > p.deadline:
            raise AppError("APPROVAL_EXPIRED", 410, call_id=call_id)
        return p

    def approve(self, call_id: str, args_hash: str, remember: bool = False) -> Pending:
        p = self.get(call_id)
        if not hmac.compare_digest(str(args_hash), p.args_hash):
            raise AppError("APPROVAL_MISMATCH", 409, call_id=call_id)
        self._pending.pop(call_id, None)
        p.future.set_result(Decision(approved=True, remember=remember))
        return p

    def deny(self, call_id: str) -> Pending:
        p = self.get(call_id)
        self._pending.pop(call_id, None)
        p.future.set_result(Decision())
        return p

    def close(self, call_id: str) -> None:
        self._pending.pop(call_id, None)

    def cancel(self, chat_id: str | None = None, message_id: str | None = None) -> int:
        """Cancel waiting calls: all of them, or one chat's, or one reply's."""
        hit = [
            p
            for p in self._pending.values()
            if (chat_id is None or p.chat_id == chat_id) and (message_id is None or p.message_id == message_id)
        ]
        for p in hit:
            self._pending.pop(p.call_id, None)
            if not p.future.done():
                p.future.set_result(Decision(cancelled=True))
        return len(hit)
