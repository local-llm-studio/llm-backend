"""Ollama: /api/tags, /api/ps and /api/chat (NDJSON streaming)."""

import json
from collections.abc import AsyncIterator

import httpx

from ..errors import AppError
from .base import STREAM_TIMEOUT, Capabilities, ChatEvent, ChatParams, ModelInfo, Provider


class OllamaProvider(Provider):
    name = "ollama"

    def capabilities(self) -> Capabilities:
        # pull: POST /api/pull, delete: DELETE /api/delete, loaded: GET /api/ps,
        # unload: request with keep_alive=0, context: options.num_ctx, embeddings: /api/embed
        return Capabilities(
            can_pull=True,
            can_delete=True,
            can_list_loaded=True,
            can_unload=True,
            context_per_request=True,
            embeddings=True,
        )

    async def _get(self, path: str) -> dict:
        try:
            async with self.client() as c:
                r = await c.get(path)
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if r.status_code != 200:
            raise self.http_error(r.status_code, r.text)
        return r.json()

    async def list_models(self) -> list[ModelInfo]:
        data = await self._get("/api/tags")
        return [ModelInfo(m["name"], m.get("size")) for m in data.get("models", [])]

    async def list_loaded(self) -> list[str]:
        data = await self._get("/api/ps")
        return [m["name"] for m in data.get("models", [])]

    async def stream_chat(self, model: str, messages: list[dict], params: ChatParams) -> AsyncIterator[ChatEvent]:
        options = {
            k: v
            for k, v in {
                "temperature": params.temperature,
                "num_predict": params.max_tokens,
                "num_ctx": params.num_ctx,
            }.items()
            if v is not None
        }
        body = {"model": model, "messages": messages, "stream": True}
        if options:
            body["options"] = options
        try:
            async with self.client(STREAM_TIMEOUT) as c, c.stream("POST", "/api/chat", json=body) as r:
                if r.status_code != 200:
                    text = (await r.aread()).decode("utf-8", "replace")
                    raise self._error(r.status_code, text, model)
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise self._error(500, str(data["error"]), model)
                    message = data.get("message") or {}
                    if message.get("thinking"):
                        yield ChatEvent(reasoning=message["thinking"])
                    if message.get("content"):
                        yield ChatEvent(text=message["content"])
                    if data.get("done"):
                        count, duration = data.get("eval_count"), data.get("eval_duration")
                        tps = count / (duration / 1e9) if count and duration else None
                        yield ChatEvent(
                            done=True,
                            prompt_tokens=data.get("prompt_eval_count"),
                            completion_tokens=count,
                            tokens_per_sec=tps,
                        )
        except httpx.HTTPError as e:
            raise self.unreachable() from e

    def _error(self, status: int, text: str, model: str) -> AppError:
        if status == 404 or "not found" in text.lower():
            return AppError("MODEL_NOT_FOUND", 404, provider=self.name, model=model)
        return self.http_error(status, text)
