"""Common provider interface for Ollama and LM Studio.

Each provider takes a base URL (validated and saved in Settings) and talks only to that URL.
Errors are raised as AppError codes; the frontend translates them.
"""

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..errors import AppError

# connect quickly, but allow a long wait for the first token while a model loads
STREAM_TIMEOUT = httpx.Timeout(10.0, read=600.0)
# Embedding a batch can wait for the model to load.
EMBED_TIMEOUT = httpx.Timeout(10.0, read=300.0)
QUICK_TIMEOUT = httpx.Timeout(3.0)
THINK_BLOCK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)


@dataclass
class ModelInfo:
    name: str
    size_bytes: int | None = None
    # Context window in tokens: the loaded instance's setting if loaded, else the model maximum.
    context_length: int | None = None


@dataclass
class Capabilities:
    can_pull: bool = False
    can_delete: bool = False
    can_list_loaded: bool = False
    can_unload: bool = False
    can_cancel_pull: bool = False  # stopping our request also stops the provider's download
    context_per_request: bool = False
    embeddings: bool = False
    tool_calling: bool = False  # the chat API accepts tools; each model is checked by supports_tools()
    # a request ending with an assistant message continues that text ("Continue" on a stopped answer)
    continue_reply: bool = False


@dataclass
class PullProgress:
    """Download progress. Byte counts are None until the provider reports them."""

    completed: int | None = None
    total: int | None = None
    done: bool = False


@dataclass
class ChatParams:
    temperature: float | None = None
    max_tokens: int | None = None
    num_ctx: int | None = None
    think: str | None = None  # "off" asks the model not to think first; None: its own way ("auto" is
    # resolved per question before the provider sees it, app/services/think.py)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ChatParams":
        return cls(**{k: d.get(k) for k in ("temperature", "max_tokens", "num_ctx", "think")})


NO_THINK = "/no_think"  # the Qwen3 soft switch: answer without a thinking part


def without_thinking(messages: list[dict]) -> list[dict]:
    """The messages with the no-thinking switch in the system message (models that do not know
    it ignore one short line)."""
    if messages and messages[0].get("role") == "system":
        first = messages[0]
        return [{**first, "content": f"{first.get('content') or ''}\n\n{NO_THINK}"}, *messages[1:]]
    return [{"role": "system", "content": NO_THINK}, *messages]


@dataclass
class ChatEvent:
    """A text delta, a reasoning ("thinking") delta, or (once, at the end) usage numbers.

    Reasoning text is not shown or saved; it only marks that the model is working and
    starts the tokens/sec clock, since providers count reasoning tokens as completion tokens.
    """

    text: str = ""
    reasoning: str = ""
    done: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # tokens/sec measured by the provider itself, when it reports generation time
    tokens_per_sec: float | None = None
    # Tool calls the model asks for (Agent mode). Sent once each, after their arguments are complete.
    tool_calls: list["ToolCallRequest"] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallRequest:
    """A tool call proposed by the model. `arguments` is None when they were not valid JSON."""

    id: str
    name: str
    arguments: dict[str, Any] | None
    raw: str = ""


def parse_arguments(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    try:
        value = json.loads(raw or "{}")
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


class Provider:
    name: str = ""

    def __init__(self, base_url: str, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._transport = transport  # tests inject a mock transport

    def client(self, timeout: httpx.Timeout = QUICK_TIMEOUT) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout, transport=self._transport)

    def capabilities(self) -> Capabilities:
        raise NotImplementedError

    async def list_models(self) -> list[ModelInfo]:
        raise NotImplementedError

    async def list_loaded(self) -> list[str]:
        raise AppError("NOT_SUPPORTED", provider=self.name, action="list_loaded")

    def stream_chat(
        self, model: str, messages: list[dict], params: ChatParams, tools: list[dict] | None = None
    ) -> AsyncIterator[ChatEvent]:
        """`tools` are OpenAI-style function definitions (Agent mode); both providers accept them."""
        raise NotImplementedError

    async def supports_tools(self, model: str) -> bool:
        """Whether this model is known to handle tool calls. False when unsure."""
        return False

    async def supports_vision(self, model: str) -> bool:
        """Whether this model accepts images. False when unsure."""
        return False

    def user_message_with_images(self, text: str, images: list[tuple[str, str]]) -> dict:
        """A user message with images given as (mime, base64), OpenAI format."""
        parts: list[dict] = [{"type": "text", "text": text}]
        parts += [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}} for mime, data in images]
        return {"role": "user", "content": parts}

    def assistant_tool_message(self, text: str, calls: list[ToolCallRequest]) -> dict:
        """The model's turn that asked for tools, as sent back in the next request (OpenAI format)."""
        return {
            "role": "assistant",
            "content": text,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments or {}, ensure_ascii=False)},
                }
                for c in calls
            ],
        }

    def tool_result_message(self, call: ToolCallRequest, content: str) -> dict:
        return {"role": "tool", "tool_call_id": call.id, "content": content}

    async def complete(
        self, model: str, messages: list[dict], max_tokens: int | None = None, think: str | None = None
    ) -> str:
        """Whole answer as text (for titles and summaries). Reasoning is dropped, including
        <think>…</think> blocks some models write into the answer itself. think="off" for the short
        helper calls before an answer: a thinking model would otherwise think first, and the user
        waits for it."""
        text = ""
        params = ChatParams(temperature=0.2, max_tokens=max_tokens, think=think)
        async for ev in self.stream_chat(model, messages, params):
            text += ev.text
        return THINK_BLOCK.sub("", text).strip()

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        """One vector per text (Knowledge page)."""
        raise AppError("NOT_SUPPORTED", provider=self.name, action="embed")

    async def list_embedding_models(self) -> list[ModelInfo]:
        """Models that can make embeddings, as far as the provider tells."""
        return await self.list_models()

    def _embed_result(self, vectors: object, count: int, model: str) -> list[list[float]]:
        ok = isinstance(vectors, list) and len(vectors) == count and all(isinstance(v, list) and v for v in vectors)
        if not ok:
            raise AppError("EMBED_FAILED", 502, provider=self.name, model=model)
        return vectors  # type: ignore[return-value]

    def pull(self, model: str) -> AsyncIterator[PullProgress]:
        raise AppError("NOT_SUPPORTED", provider=self.name, action="pull")

    async def delete_model(self, model: str) -> None:
        raise AppError("NOT_SUPPORTED", provider=self.name, action="delete")

    async def unload(self, model: str) -> None:
        raise AppError("NOT_SUPPORTED", provider=self.name, action="unload")

    async def ping(self) -> bool:
        try:
            await self.list_models()
            return True
        except AppError:
            return False

    def unreachable(self) -> AppError:
        return AppError("PROVIDER_UNREACHABLE", 502, provider=self.name, url=self.base_url)

    def http_error(self, status: int, detail: str = "") -> AppError:
        return AppError("PROVIDER_HTTP_ERROR", 502, provider=self.name, http_status=status, detail=detail[:300])
