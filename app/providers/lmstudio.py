"""LM Studio.

Models: the native REST API (LM Studio 0.4.0+): GET /api/v1/models lists models with size and
loaded instances; load/unload/download endpoints exist. Older versions fall back to the
OpenAI-compatible GET /v1/models. Chat always uses the OpenAI-compatible
/v1/chat/completions (SSE). Docs: https://lmstudio.ai/docs/developer/rest
"""

import asyncio
import json
from collections.abc import AsyncIterator

import httpx

from ..errors import AppError
from .base import (
    EMBED_TIMEOUT,
    STREAM_TIMEOUT,
    Capabilities,
    ChatEvent,
    ChatParams,
    ModelInfo,
    Provider,
    PullProgress,
    ToolCallRequest,
    parse_arguments,
    without_thinking,
)

POLL_SECONDS = 1.0


class LMStudioProvider(Provider):
    name = "lmstudio"

    def __init__(self, base_url: str, transport: httpx.AsyncBaseTransport | None = None):
        super().__init__(base_url, transport)
        self.native_api: bool | None = None  # None until the first successful model listing

    def capabilities(self) -> Capabilities:
        # The v1 REST API documents download (+ status), load and unload, but no delete endpoint
        # and no way to cancel a download.
        # Context length is set when a model is loaded, not per request.
        # Tools: OpenAI-compatible "tools" on /v1/chat/completions (per model: supports_tools).
        # Continue: tested 2026-10-15 with google/gemma-4-e2b (a trailing assistant "1, 2, 3, 4,"
        # came back as " 5, 6, ..."); not documented, and it depends on each model's chat template.
        native = bool(self.native_api)
        return Capabilities(
            can_pull=native,
            can_list_loaded=native,
            can_unload=native,
            embeddings=True,
            tool_calling=True,
            continue_reply=True,
        )

    async def supports_tools(self, model: str) -> bool:
        """Only models LM Studio marks as trained for tool use. Older versions do not say: False."""
        return bool((await self._model_capabilities(model)).get("trained_for_tool_use"))

    async def supports_vision(self, model: str) -> bool:
        return bool((await self._model_capabilities(model)).get("vision"))

    async def _model_capabilities(self, model: str) -> dict:
        for m in await self._native_models() or []:
            if m.get("key") == model:
                return m.get("capabilities") or {}
        return {}

    async def _native_models(self) -> list[dict] | None:
        """Models from /api/v1/models, or None if this LM Studio version does not have it."""
        try:
            async with self.client() as c:
                r = await c.get("/api/v1/models")
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            raise self.http_error(r.status_code, r.text)
        return r.json().get("models", [])

    async def native_models(self) -> list[dict] | None:
        """The full /api/v1/models entries (publisher, key, size_bytes, ...), or None."""
        return await self._native_models()

    async def list_models(self) -> list[ModelInfo]:
        native = await self._native_models()
        self.native_api = native is not None
        if native is not None:
            # Embedding models cannot chat, so they are not offered here.
            return [
                ModelInfo(m["key"], m.get("size_bytes"), _context_length(m))
                for m in native
                if m.get("type", "llm") == "llm"
            ]
        try:
            async with self.client() as c:
                r = await c.get("/v1/models")
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if r.status_code != 200:
            raise self.http_error(r.status_code, r.text)
        return [ModelInfo(m["id"]) for m in r.json().get("data", [])]

    async def list_loaded(self) -> list[str]:
        native = await self._native_models()
        if native is None:
            raise AppError("NOT_SUPPORTED", provider=self.name, action="list_loaded")
        return [m["key"] for m in native if m.get("loaded_instances")]

    async def _post(self, path: str, body: dict) -> dict:
        try:
            async with self.client(httpx.Timeout(30.0, connect=3.0)) as c:
                r = await c.post(path, json=body)
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if r.status_code == 404:
            raise AppError("NOT_SUPPORTED", provider=self.name, action=path.rsplit("/", 1)[-1])
        if r.status_code != 200:
            raise self.http_error(r.status_code, r.text)
        return r.json()

    async def pull(self, model: str, quantization: str | None = None) -> AsyncIterator[PullProgress]:
        """POST /api/v1/models/download, then poll /api/v1/models/download/status/{job_id}.

        `model` is a catalog key or a Hugging Face link; `quantization` (e.g. Q4_K_M) only works
        with a link (LM Studio REST docs)."""
        body = {"model": model, **({"quantization": quantization} if quantization else {})}
        job = await self._post("/api/v1/models/download", body)
        total = job.get("total_size_bytes")
        status = job.get("status")
        while True:
            if status in ("completed", "already_downloaded"):
                yield PullProgress(completed=total, total=total, done=True)
                return
            if status == "failed":
                raise AppError("PULL_FAILED", 502, provider=self.name, model=model, detail="failed")
            yield PullProgress(completed=job.get("downloaded_bytes"), total=total)
            await asyncio.sleep(POLL_SECONDS)
            try:
                async with self.client() as c:
                    r = await c.get(f"/api/v1/models/download/status/{job['job_id']}")
            except httpx.HTTPError as e:
                raise self.unreachable() from e
            if r.status_code != 200:
                raise self.http_error(r.status_code, r.text)
            job = r.json()
            total = job.get("total_size_bytes") or total
            status = job.get("status")

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        """OpenAI-compatible POST /v1/embeddings."""
        try:
            async with self.client(EMBED_TIMEOUT) as c:
                r = await c.post("/v1/embeddings", json={"model": model, "input": texts})
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if r.status_code != 200:
            err = self._error(r.status_code, r.text, model)
            if err.code == "MODEL_NOT_FOUND":
                raise err
            raise AppError("EMBED_FAILED", 502, provider=self.name, model=model, detail=r.text[:300])
        data = sorted(r.json().get("data") or [], key=lambda d: d.get("index", 0))
        return self._embed_result([d.get("embedding") for d in data], len(texts), model)

    async def list_embedding_models(self) -> list[ModelInfo]:
        native = await self._native_models()
        if native is None:  # before 0.4.0 there is no type: offer everything
            return await self.list_models()
        return [ModelInfo(m["key"], m.get("size_bytes")) for m in native if m.get("type") == "embedding"]

    async def unload(self, model: str) -> None:
        native = await self._native_models()
        if native is None:
            raise AppError("NOT_SUPPORTED", provider=self.name, action="unload")
        for m in native:
            if m.get("key") == model:
                for inst in m.get("loaded_instances") or []:
                    await self._post("/api/v1/models/unload", {"instance_id": inst["id"]})

    async def stream_chat(
        self, model: str, messages: list[dict], params: ChatParams, tools: list[dict] | None = None
    ) -> AsyncIterator[ChatEvent]:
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
        if params.think == "off":
            body["messages"] = without_thinking(messages)
        if tools:
            body["tools"] = tools
        usage = None
        # Tool calls arrive in pieces (name first, then argument text), joined by their index.
        calls: dict[int, dict] = {}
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
                        delta = choice.get("delta") or {}
                        if delta.get("reasoning_content"):
                            yield ChatEvent(reasoning=delta["reasoning_content"])
                        if delta.get("content"):
                            yield ChatEvent(text=delta["content"])
                        for part in delta.get("tool_calls") or []:
                            call = calls.setdefault(part.get("index", len(calls)), {"id": "", "name": "", "args": ""})
                            fn = part.get("function") or {}
                            call["id"] = part.get("id") or call["id"]
                            call["name"] += fn.get("name") or ""
                            call["args"] += fn.get("arguments") or ""
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if calls:
            yield ChatEvent(
                tool_calls=[
                    ToolCallRequest(
                        id=c["id"] or f"call_{i}", name=c["name"], arguments=parse_arguments(c["args"]), raw=c["args"]
                    )
                    for i, c in sorted(calls.items())
                ]
            )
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


def _context_length(model: dict) -> int | None:
    for inst in model.get("loaded_instances") or []:
        length = (inst.get("config") or {}).get("context_length")
        if length:
            return length
    return model.get("max_context_length")
