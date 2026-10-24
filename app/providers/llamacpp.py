"""A My AI model in the built-in llama-server (app/services/llama_server.py).

llama-server speaks the same OpenAI-compatible /v1/chat/completions as LM Studio, so the chat
itself is LM Studio's code; what differs: the server is started on the first request (it may take
a while to load the model), every request carries the server's API key, and there is one model,
the AI's own file. Not in PROVIDERS: only chats that use a My AI get it (Settings › My AI).
"""

from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from ..errors import AppError
from ..services.llama_server import LlamaEngine
from .base import QUICK_TIMEOUT, Capabilities, ChatEvent, ChatParams, ModelInfo
from .lmstudio import LMStudioProvider


def alternate_roles(messages: list[dict]) -> list[dict]:
    """Join neighbouring user (or assistant) messages into one, and any later system message into
    the first one. With --jinja the model's own chat template is applied, and many templates refuse
    anything but one system message, then user/assistant/user/... (a question whose answer failed
    leaves two user messages in a row); LM Studio is more lenient. Messages with tool calls, tool
    results and images are kept as they are."""
    out: list[dict] = []
    for m in messages:
        prev = out[-1] if out else None
        if m.get("role") == "system" and out and out[0].get("role") == "system" and isinstance(m.get("content"), str):
            out[0] = {**out[0], "content": out[0]["content"] + "\n\n" + m["content"]}
            continue
        joinable = (
            prev is not None
            and m.get("role") in ("user", "assistant")
            and prev.get("role") == m.get("role")
            and isinstance(prev.get("content"), str)
            and isinstance(m.get("content"), str)
            and not prev.get("tool_calls")
            and not m.get("tool_calls")
        )
        if joinable:
            out[-1] = {**prev, "content": prev["content"] + "\n\n" + m["content"]}
        else:
            out.append(dict(m))
    return out


class LlamaCppProvider(LMStudioProvider):
    name = "llamacpp"

    def __init__(
        self,
        engine: LlamaEngine,
        gguf: Path,
        alias: str,
        device: str,
        context: int,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        super().__init__("http://127.0.0.1", transport)
        self.engine, self.gguf, self.alias, self.device, self.context = engine, gguf, alias, device, context
        self._key = ""

    def client(self, timeout: httpx.Timeout = QUICK_TIMEOUT) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            transport=self._transport,
            headers={"Authorization": f"Bearer {self._key}"},
        )

    async def _ready(self) -> None:
        self.base_url, self._key = await self.engine.ensure(self.gguf, self.alias, self.device, self.context)

    def capabilities(self) -> Capabilities:
        # one model, loaded by the app: nothing to pull, list or unload from the Models page
        return Capabilities(tool_calling=True)

    async def list_models(self) -> list[ModelInfo]:
        """The AI's own file, with the context size the server is started with (no start needed)."""
        size = self.gguf.stat().st_size if self.gguf.is_file() else None
        return [ModelInfo(self.alias, size, self.context)]

    async def ping(self) -> bool:
        return self.gguf.is_file()

    async def supports_tools(self, model: str) -> bool:
        """Whether the model's chat template can write tool calls (--jinja). Not known until a
        request with tools was tried: until then yes, and stream_chat falls back if it cannot."""
        return self.engine.tool_support.get(str(self.gguf), True)

    async def supports_vision(self, model: str) -> bool:
        return False

    async def unload(self, model: str) -> None:
        self.engine.stop()

    async def stream_chat(
        self, model: str, messages: list[dict], params: ChatParams, tools: list[dict] | None = None
    ) -> AsyncIterator[ChatEvent]:
        await self._ready()
        sent = alternate_roles(messages)
        try:
            async for ev in super().stream_chat(self.alias, sent, params, tools):
                yield ev
        except AppError as e:
            # llama.cpp builds a tool-call parser from the chat template; a template that cannot
            # take tools fails before any text, so this answer goes without them, and so do later ones
            if not tools or "generate parser" not in str(e.params.get("detail", "")):
                raise
            self.engine.tool_support[str(self.gguf)] = False
            async for ev in super().stream_chat(self.alias, sent, params, None):
                yield ev
