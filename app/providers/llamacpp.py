"""A My AI model in the built-in llama-server (app/services/llama_server.py).

llama-server speaks the same OpenAI-compatible /v1/chat/completions as LM Studio, so the chat
itself is LM Studio's code; what differs: the server is started on the first request (it may take
a while to load the model), every request carries the server's API key, and there is one model,
the AI's own file. Not in PROVIDERS: only chats that use a My AI get it (Settings › My AI).
"""

from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from ..services.llama_server import LlamaEngine
from .base import QUICK_TIMEOUT, Capabilities, ChatEvent, ChatParams, ModelInfo
from .lmstudio import LMStudioProvider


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
        return True  # --jinja: the model's chat template decides how tools are written

    async def supports_vision(self, model: str) -> bool:
        return False

    async def unload(self, model: str) -> None:
        self.engine.stop()

    async def stream_chat(
        self, model: str, messages: list[dict], params: ChatParams, tools: list[dict] | None = None
    ) -> AsyncIterator[ChatEvent]:
        await self._ready()
        async for ev in super().stream_chat(self.alias, messages, params, tools):
            yield ev
