"""LM Studio via its OpenAI-compatible API: /v1/models and /v1/chat/completions (SSE)."""

import json
from collections.abc import AsyncIterator

import httpx

from ..errors import AppError
from .base import STREAM_TIMEOUT, Capabilities, ChatEvent, ChatParams, ModelInfo, Provider


class LMStudioProvider(Provider):
    name = "lmstudio"

    def capabilities(self) -> Capabilities:
        # Not confirmed through a stable HTTP API yet, so reported as unsupported:
        # pull/delete/unload (LM Studio app or `lms` CLI), list loaded (beta /api/v0 only),
        # per-request context length (set when the model is loaded).
        # /v1/embeddings exists in the OpenAI-compatible API.
        return Capabilities(embeddings=True)

    async def list_models(self) -> list[ModelInfo]:
        try:
            async with self.client() as c:
                r = await c.get("/v1/models")
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if r.status_code != 200:
            raise self.http_error(r.status_code, r.text)
        return [ModelInfo(m["id"]) for m in r.json().get("data", [])]

    async def stream_chat(self, model: str, messages: list[dict], params: ChatParams) -> AsyncIterator[ChatEvent]:
        body: dict = {
            "model": model,
            "messages": messages,
            "stream": True,
            # Ask for token counts in the last chunk; ignored by servers that do not support it.
            "stream_options": {"include_usage": True},
        }
        if params.temperature is not None:
            body["temperature"] = params.temperature
        if params.max_tokens is not None:
            body["max_tokens"] = params.max_tokens
        usage = None
        try:
            async with self.client(STREAM_TIMEOUT) as c, c.stream("POST", "/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    text = (await r.aread()).decode("utf-8", "replace")
                    raise self._error(r.status_code, text, model)
                async for line in r.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    if "error" in data:
                        raise self._error(500, json.dumps(data["error"]), model)
                    usage = data.get("usage") or usage
                    for choice in data.get("choices") or []:
                        text = (choice.get("delta") or {}).get("content") or ""
                        if text:
                            yield ChatEvent(text=text)
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        yield ChatEvent(
            done=True,
            prompt_tokens=(usage or {}).get("prompt_tokens"),
            completion_tokens=(usage or {}).get("completion_tokens"),
        )

    def _error(self, status: int, text: str, model: str) -> AppError:
        low = text.lower()
        if status == 404 or ("model" in low and ("not found" in low or "no models loaded" in low)):
            return AppError("MODEL_NOT_FOUND", 404, provider=self.name, model=model)
        return self.http_error(status, text)
