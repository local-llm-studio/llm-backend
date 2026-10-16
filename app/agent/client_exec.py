"""Tools that run in the open app (PHASE12.md item 97; threat model T-17).

`run_python` runs in the browser's Python sandbox. The agent loop sends the code to the app
(SSE `tool_client_exec`) and waits here; the app posts the output back with the call's
single-use nonce. Results are kept in memory only, like approvals.
"""

import asyncio
import hmac
import secrets
from dataclasses import dataclass, field


@dataclass
class _Waiting:
    nonce: str
    future: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())


class ClientExec:
    def __init__(self) -> None:
        self._calls: dict[str, _Waiting] = {}

    def open(self, call_id: str) -> tuple[str, asyncio.Future]:
        w = _Waiting(secrets.token_urlsafe(24))
        self._calls[call_id] = w
        return w.nonce, w.future

    def resolve(self, call_id: str, nonce: str, result: dict) -> bool:
        """True when the result was for a waiting call with the right nonce (then it is used up)."""
        w = self._calls.get(call_id)
        if w is None or w.future.done() or not hmac.compare_digest(w.nonce, nonce):
            return False
        del self._calls[call_id]
        w.future.set_result(result)
        return True

    def close(self, call_id: str) -> None:
        w = self._calls.pop(call_id, None)
        if w and not w.future.done():
            w.future.cancel()
