"""Ollama: /api/tags, /api/ps, /api/chat (NDJSON streaming), /api/pull, /api/delete.

Docs: https://github.com/ollama/ollama/blob/main/docs/api.md
"""

import json
from collections.abc import AsyncIterator

import httpx

from ..errors import AppError
from ..models import new_id
from .base import (
    EMBED_TIMEOUT,
    QUICK_TIMEOUT,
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


class OllamaProvider(Provider):
    name = "ollama"
    # Phase 13: sent as keep_alive with each chat (setting providers.ollama.keep_alive); None: Ollama's own 5m
    keep_alive: str | None = None

    def capabilities(self) -> Capabilities:
        # pull: POST /api/pull, delete: DELETE /api/delete, loaded: GET /api/ps,
        # unload: request with keep_alive=0, context: options.num_ctx, embeddings: /api/embed,
        # tools: /api/chat "tools" (per model: /api/show capabilities)
        return Capabilities(
            can_pull=True,
            can_delete=True,
            can_list_loaded=True,
            can_unload=True,
            can_cancel_pull=True,  # Ollama stops when the request closes; the next pull resumes
            context_per_request=True,
            embeddings=True,
            tool_calling=True,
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

    async def stream_chat(
        self, model: str, messages: list[dict], params: ChatParams, tools: list[dict] | None = None
    ) -> AsyncIterator[ChatEvent]:
        options = {
            k: v
            for k, v in {
                "temperature": params.temperature,
                "num_predict": params.max_tokens,
                "num_ctx": params.num_ctx,
            }.items()
            if v is not None
        }
        body: dict = {"model": model, "messages": messages, "stream": True}
        if self.keep_alive:
            body["keep_alive"] = self.keep_alive  # Phase 13: how long the model stays loaded after
        if options:
            body["options"] = options
        if params.think == "off":
            body["messages"] = without_thinking(messages)
            if "thinking" in await self._capabilities_or_none(model):
                body["think"] = False  # only models that can think accept the field
        if tools:
            body["tools"] = tools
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
                    if message.get("tool_calls"):
                        # Ollama sends each call whole, with arguments as an object.
                        yield ChatEvent(tool_calls=[_tool_call(tc) for tc in message["tool_calls"]])
                    if data.get("done"):
                        count, duration = data.get("eval_count"), data.get("eval_duration")
                        tps = count / (duration / 1e9) if count and duration else None
                        load = data.get("load_duration")  # nanoseconds; small when it was loaded already
                        yield ChatEvent(
                            done=True,
                            prompt_tokens=data.get("prompt_eval_count"),
                            completion_tokens=count,
                            tokens_per_sec=tps,
                            extra={"load_ms": int(load / 1e6)} if load else {},
                        )
        except httpx.HTTPError as e:
            raise self.unreachable() from e

    async def supports_tools(self, model: str) -> bool:
        """POST /api/show lists the model's capabilities; "tools" means it was made for tool calls."""
        return "tools" in await self._capabilities(model)

    async def supports_vision(self, model: str) -> bool:
        return "vision" in await self._capabilities(model)

    def user_message_with_images(self, text: str, images: list[tuple[str, str]]) -> dict:
        return {"role": "user", "content": text, "images": [data for _mime, data in images]}

    async def _capabilities_or_none(self, model: str) -> list[str]:
        try:
            return await self._capabilities(model)
        except AppError:
            return []

    async def _capabilities(self, model: str) -> list[str]:
        try:
            async with self.client() as c:
                r = await c.post("/api/show", json={"model": model})
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if r.status_code != 200:
            raise self._error(r.status_code, r.text, model)
        return list(r.json().get("capabilities") or [])

    def assistant_tool_message(self, text: str, calls: list[ToolCallRequest]) -> dict:
        return {
            "role": "assistant",
            "content": text,
            "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments or {}}} for c in calls],
        }

    def tool_result_message(self, call: ToolCallRequest, content: str) -> dict:
        return {"role": "tool", "content": content, "tool_name": call.name}

    async def pull(self, model: str) -> AsyncIterator[PullProgress]:
        """Progress comes per layer (digest); the totals are summed over the layers seen so far."""
        totals: dict[str, int] = {}
        done_bytes: dict[str, int] = {}
        try:
            async with (
                self.client(STREAM_TIMEOUT) as c,
                c.stream("POST", "/api/pull", json={"model": model, "stream": True}) as r,
            ):
                if r.status_code != 200:
                    text = (await r.aread()).decode("utf-8", "replace")
                    raise AppError("PULL_FAILED", 502, provider=self.name, model=model, detail=text[:300])
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise AppError(
                            "PULL_FAILED", 502, provider=self.name, model=model, detail=str(data["error"])[:300]
                        )
                    digest = data.get("digest")
                    if digest and data.get("total"):
                        totals[digest] = data["total"]
                        done_bytes[digest] = data.get("completed") or 0
                    if data.get("status") == "success":
                        total = sum(totals.values()) or None
                        yield PullProgress(completed=total, total=total, done=True)
                        return
                    yield PullProgress(
                        completed=sum(done_bytes.values()) if totals else None, total=sum(totals.values()) or None
                    )
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        raise AppError("PULL_FAILED", 502, provider=self.name, model=model, detail="incomplete")

    async def _send(self, method: str, path: str, body: dict, model: str) -> None:
        try:
            async with self.client(httpx.Timeout(30.0, connect=QUICK_TIMEOUT.connect)) as c:
                r = await c.request(method, path, json=body)
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if r.status_code != 200:
            raise self._error(r.status_code, r.text, model)

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        try:
            async with self.client(EMBED_TIMEOUT) as c:
                r = await c.post("/api/embed", json={"model": model, "input": texts})
        except httpx.HTTPError as e:
            raise self.unreachable() from e
        if r.status_code != 200:
            err = self._error(r.status_code, r.text, model)
            if err.code == "MODEL_NOT_FOUND":
                raise err
            raise AppError("EMBED_FAILED", 502, provider=self.name, model=model, detail=r.text[:300])
        return self._embed_result(r.json().get("embeddings"), len(texts), model)

    async def delete_model(self, model: str) -> None:
        await self._send("DELETE", "/api/delete", {"model": model}, model)

    async def unload(self, model: str) -> None:
        # A request with keep_alive 0 and no prompt unloads the model right away.
        await self._send("POST", "/api/generate", {"model": model, "keep_alive": 0}, model)

    def _error(self, status: int, text: str, model: str) -> AppError:
        if status == 404 or "not found" in text.lower():
            return AppError("MODEL_NOT_FOUND", 404, provider=self.name, model=model)
        return self.http_error(status, text)


def _tool_call(tc: dict) -> ToolCallRequest:
    fn = tc.get("function") or {}
    raw = fn.get("arguments")
    return ToolCallRequest(
        id=tc.get("id") or f"call_{new_id()}",
        name=str(fn.get("name") or ""),
        arguments=parse_arguments(raw),
        raw=raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False),
    )
