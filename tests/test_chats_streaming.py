import asyncio
import json

import httpx
import respx
from sqlmodel import Session

from app.models import Chat, Message
from app.providers.base import ChatEvent, ChatParams, Provider
from app.services import streaming

OLLAMA = "http://localhost:11434"


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def new_chat(client, model="a:1b"):
    chat = client.post("/api/chats").json()
    return client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": model}).json()


def mock_ollama_reply(*parts):
    lines = [json.dumps({"message": {"content": p}, "done": False}) for p in parts]
    lines.append(json.dumps({"done": True, "eval_count": 4, "eval_duration": 1_000_000_000, "prompt_eval_count": 9}))
    return respx.post(f"{OLLAMA}/api/chat").respond(text="\n".join(lines) + "\n")


@respx.mock
def test_send_streams_and_saves(client):
    mock_ollama_reply("Hello", " there")
    chat = new_chat(client)
    r = client.post(f"/api/chats/{chat['id']}/messages", json={"content": "Hi   model, how are you?"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["start", "delta", "delta", "done"]
    done = events[-1][1]["message"]
    assert done["status"] == "complete" and done["content"] == "Hello there" and done["tokens_per_sec"] == 4.0
    assert done["prompt_tokens"] == 9

    detail = client.get(f"/api/chats/{chat['id']}").json()
    assert detail["title"] == "Hi model, how are you?"
    assert [(m["role"], m["content"], m["status"]) for m in detail["messages"]] == [
        ("user", "Hi   model, how are you?", "complete"),
        ("assistant", "Hello there", "complete"),
    ]
    assert detail["messages"][1]["model"] == "a:1b" and detail["messages"][1]["provider"] == "ollama"
    assert detail["messages"][1]["duration_ms"] is not None


@respx.mock
def test_history_includes_system_prompt_and_previous_turns(client):
    route = mock_ollama_reply("ok")
    chat = new_chat(client)
    client.patch(f"/api/chats/{chat['id']}", json={"system_prompt": "Be brief."})
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "one"})
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "two"})
    sent = json.loads(route.calls[-1].request.content)["messages"]
    assert sent == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "two"},
    ]
    # The next new chat inherits the last system prompt, provider and model.
    nxt = client.post("/api/chats").json()
    assert (nxt["system_prompt"], nxt["provider"], nxt["model"]) == ("Be brief.", "ollama", "a:1b")


@respx.mock
def test_unreachable_provider_is_saved_as_error(client):
    respx.post(f"{OLLAMA}/api/chat").mock(side_effect=httpx.ConnectError("refused"))
    chat = new_chat(client)
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "hi"}).text)
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "PROVIDER_UNREACHABLE"
    msg = client.get(f"/api/chats/{chat['id']}").json()["messages"][-1]
    assert (msg["status"], msg["error_code"]) == ("error", "PROVIDER_UNREACHABLE")


@respx.mock
def test_missing_model_error_code(client):
    respx.post(f"{OLLAMA}/api/chat").respond(404, json={"error": "model 'nope' not found"})
    chat = new_chat(client, model="nope")
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "hi"}).text)
    assert events[-1][1]["code"] == "MODEL_NOT_FOUND" and events[-1][1]["params"]["model"] == "nope"


def test_no_model_selected(client):
    chat = client.post("/api/chats").json()
    r = client.post(f"/api/chats/{chat['id']}/messages", json={"content": "hi"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "NO_MODEL_SELECTED"


@respx.mock
def test_regenerate_creates_sibling_version(client):
    mock_ollama_reply("first")
    chat = new_chat(client)
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "hi"})
    first = client.get(f"/api/chats/{chat['id']}").json()["messages"][-1]
    mock_ollama_reply("second")
    client.post(f"/api/messages/{first['id']}/regenerate")
    msgs = client.get(f"/api/chats/{chat['id']}").json()["messages"]
    assert len(msgs) == 2 and msgs[-1]["content"] == "second"
    assert msgs[-1]["version"]["index"] == 2 and msgs[-1]["version"]["count"] == 2
    assert msgs[-1]["parent_id"] == first["parent_id"]


@respx.mock
def test_regenerate_with_another_model_keeps_the_chats_model(client):
    mock_ollama_reply("first")
    chat = new_chat(client)
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "hi"})
    first = client.get(f"/api/chats/{chat['id']}").json()["messages"][-1]
    route = mock_ollama_reply("second")
    client.post(f"/api/messages/{first['id']}/regenerate", json={"provider": "ollama", "model": "b:7b"})
    assert json.loads(route.calls.last.request.content)["model"] == "b:7b"
    detail = client.get(f"/api/chats/{chat['id']}").json()
    assert (detail["messages"][-1]["model"], detail["messages"][-1]["version"]["count"]) == ("b:7b", 2)
    assert detail["model"] == "a:1b"
    both = client.get(f"/api/messages/{first['id']}/versions").json()
    assert [(m["model"], m["content"]) for m in both] == [("a:1b", "first"), ("b:7b", "second")]
    r = client.post(f"/api/messages/{first['id']}/regenerate", json={"provider": "nope", "model": "x"})
    assert r.json()["error"] == {"code": "INVALID_PARAM", "params": {"key": "provider"}}


def test_invalid_params_rejected(client):
    chat = client.post("/api/chats").json()
    r = client.patch(f"/api/chats/{chat['id']}", json={"params": {"temperature": 5}})
    assert r.json()["error"] == {"code": "INVALID_PARAM", "params": {"key": "temperature"}}
    r = client.patch(f"/api/chats/{chat['id']}", json={"params": {"temperature": 0.3, "num_ctx": 8192}})
    assert r.json()["params"] == {"temperature": 0.3, "num_ctx": 8192}


# --- service-level tests with a fake provider -------------------------------------------


class SlowProvider(Provider):
    """Yields chunks slowly so tests can observe saving and stopping mid-stream."""

    name = "fake"

    def __init__(self, chunks, delay=0.0, hang_after=None):
        super().__init__("http://localhost:1")
        self.chunks, self.delay, self.hang_after = chunks, delay, hang_after

    async def stream_chat(self, model, messages, params):
        for i, c in enumerate(self.chunks):
            if self.hang_after is not None and i == self.hang_after:
                await asyncio.sleep(3600)  # waits for a token that never comes
            await asyncio.sleep(self.delay)
            yield ChatEvent(text=c)
        yield ChatEvent(done=True)


def _setup_rows(engine):
    with Session(engine) as s:
        chat = Chat(title="t")
        s.add(chat)
        s.flush()
        user = Message(chat_id=chat.id, role="user", content="q")
        s.add(user)
        s.flush()
        reply = Message(chat_id=chat.id, parent_id=user.id, role="assistant", status="streaming")
        s.add(reply)
        s.commit()
        return reply.id


def _row(engine, mid):
    with Session(engine) as s:
        return s.get(Message, mid)


async def test_incremental_persistence(cfg, client, monkeypatch):
    from app.db import get_engine

    engine = get_engine()
    mid = _setup_rows(engine)
    monkeypatch.setattr(streaming, "FLUSH_CHARS", 3)
    seen_while_streaming = []
    gen = streaming.stream_reply(engine, SlowProvider(["abc", "def", "ghi"]), "m", [], ChatParams(), mid, {})
    async for chunk in gen:
        if chunk.startswith("event: delta"):
            row = _row(engine, mid)
            seen_while_streaming.append((row.status, row.content))
    assert seen_while_streaming[-1] == ("streaming", "abcdefghi")
    assert _row(engine, mid).status == "complete"


async def test_stop_while_waiting_for_token(client):
    from app.db import get_engine

    engine = get_engine()
    mid = _setup_rows(engine)
    gen = streaming.stream_reply(engine, SlowProvider(["a", "b"], hang_after=1), "m", [], ChatParams(), mid, {})
    out = []

    async def consume():
        async for chunk in gen:
            out.append(chunk)

    task = asyncio.create_task(consume())
    for _ in range(100):
        if any(c.startswith("event: delta") for c in out):
            break
        await asyncio.sleep(0.01)
    assert streaming.request_stop(mid) is True
    await asyncio.wait_for(task, 2)
    row = _row(engine, mid)
    assert (row.status, row.content) == ("stopped", "a")
    assert out[-1].startswith("event: done")


async def test_client_disconnect_keeps_partial_text(client):
    from app.db import get_engine

    engine = get_engine()
    mid = _setup_rows(engine)
    gen = streaming.stream_reply(engine, SlowProvider(["a", "b"], hang_after=1), "m", [], ChatParams(), mid, {})

    async def consume():
        async for _ in gen:
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.1)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    row = _row(engine, mid)
    assert (row.status, row.content) == ("stopped", "a")


class ThinkingProvider(Provider):
    """Thinks for a while (reasoning tokens), then answers quickly, like Gemma 4."""

    name = "fake"

    def __init__(self):
        super().__init__("http://localhost:1")

    async def stream_chat(self, model, messages, params):
        for _ in range(5):
            await asyncio.sleep(0.05)
            yield ChatEvent(reasoning="...")
        yield ChatEvent(text="Hi")
        yield ChatEvent(done=True, completion_tokens=10)


async def test_reasoning_is_streamed_saved_and_timed_but_kept_out_of_the_answer(client):
    from app.db import get_engine
    from app.routers.chats import _snapshot
    from app.services.chat_tree import message_dict

    engine = get_engine()
    mid = _setup_rows(engine)
    out = [c async for c in streaming.stream_reply(engine, ThinkingProvider(), "m", [], ChatParams(), mid, {})]
    thinking = [c for c in out if c.startswith("event: thinking")]
    assert len(thinking) == 5 and all('"text": "..."' in c for c in thinking)
    row = _row(engine, mid)
    assert row.content == "Hi"
    assert row.reasoning == "..." * 5
    # measured from the first to the last piece: 4 gaps of ~0.05 s
    assert row.reasoning_ms is not None and 100 <= row.reasoning_ms < 2000
    # the first piece (thinking) came after ~0.05 s: the wait before anything arrived
    assert row.first_token_ms is not None and 30 <= row.first_token_ms < row.reasoning_ms + 1000
    assert message_dict(row)["reasoning"] == "..." * 5
    assert '"reasoning": "' in out[-1]  # the done event carries it too
    # the next request's history has the answer only, never the thinking
    assert not hasattr(_snapshot(row), "reasoning") and _snapshot(row).content == "Hi"
    # 10 tokens over ~0.25 s of generation, not over the instant the answer arrived
    assert row.tokens_per_sec is not None and row.tokens_per_sec < 100


async def test_a_reply_without_reasoning_saves_none(client):
    from app.db import get_engine

    engine = get_engine()
    mid = _setup_rows(engine)
    [c async for c in streaming.stream_reply(engine, SlowProvider(["a", "b"]), "m", [], ChatParams(), mid, {})]
    row = _row(engine, mid)
    assert (row.reasoning, row.reasoning_ms) == (None, None)


def _stopped_answer(client, provider="lmstudio", status="stopped", **chat_fields):
    from app.db import get_engine

    with Session(get_engine()) as s:
        chat = Chat(title="t", provider=provider, model="m", **chat_fields)
        s.add(chat)
        s.flush()
        user = Message(chat_id=chat.id, role="user", content="Count to 5")
        s.add(user)
        s.flush()
        reply = Message(
            chat_id=chat.id,
            parent_id=user.id,
            role="assistant",
            content="1, 2,",
            status=status,
            provider=provider,
            model="m",
        )
        s.add(reply)
        s.flush()
        chat.active_leaf_id = reply.id
        s.add(chat)
        s.commit()
        return chat.id, reply.id


@respx.mock
def test_continue_adds_to_the_same_answer_and_sends_it_as_the_last_message(client):
    chat_id, mid = _stopped_answer(client)
    sse_body = 'data: {"choices":[{"delta":{"content":" 3, 4, 5"}}]}\n\ndata: [DONE]\n\n'
    route = respx.post("http://localhost:1234/v1/chat/completions").respond(
        text=sse_body, headers={"content-type": "text/event-stream"}
    )
    events = parse_sse(client.post(f"/api/messages/{mid}/continue").text)
    assert events[0][0] == "start" and events[0][1]["continued"] is True
    assert [d["text"] for e, d in events if e == "delta"] == [" 3, 4, 5"]
    sent = json.loads(route.calls.last.request.content)["messages"]
    assert sent[-1] == {"role": "assistant", "content": "1, 2,"}
    msgs = client.get(f"/api/chats/{chat_id}").json()["messages"]
    assert len(msgs) == 2 and msgs[-1]["id"] == mid  # the same message, no new version
    assert (msgs[-1]["content"], msgs[-1]["status"]) == ("1, 2, 3, 4, 5", "complete")
    assert msgs[-1]["version"]["count"] == 1


def test_continue_is_refused_where_it_cannot_work(client):
    def reason(mid):
        body = client.post(f"/api/messages/{mid}/continue").json()
        assert body["error"]["code"] == "CANNOT_CONTINUE"
        return body["error"]["params"]["reason"]

    assert reason(_stopped_answer(client, provider="ollama")[1]) == "provider"  # not tested with Ollama
    assert reason(_stopped_answer(client, status="complete")[1]) == "not_stopped"
    assert reason(_stopped_answer(client, agent_mode=True)[1]) == "agent_or_pivot"


async def test_a_think_block_in_the_answer_text_is_saved_as_thinking(client):
    from app.db import get_engine

    engine = get_engine()
    mid = _setup_rows(engine)
    chunks = ["<thi", "nk>Plan the ", "answer</think>\n", "Hi ", "there"]
    out = [c async for c in streaming.stream_reply(engine, SlowProvider(chunks), "m", [], ChatParams(), mid, {})]
    assert any(c.startswith("event: thinking") for c in out)
    row = _row(engine, mid)
    assert (row.content, row.reasoning) == ("Hi there", "Plan the answer")


class OnlyReasoningProvider(Provider):
    """LM Studio with a model it takes for a thinking one: the answer arrives as reasoning only."""

    name = "fake"

    def __init__(self):
        super().__init__("http://localhost:1")

    async def stream_chat(self, model, messages, params):
        yield ChatEvent(reasoning="ສະບາຍດີ ")
        yield ChatEvent(reasoning="ທ່ານສະບາຍດີບໍ່?")
        yield ChatEvent(done=True, completion_tokens=5)


async def test_a_reply_that_came_only_as_reasoning_is_shown_as_the_answer(client):
    from app.db import get_engine

    engine = get_engine()
    mid = _setup_rows(engine)
    out = [c async for c in streaming.stream_reply(engine, OnlyReasoningProvider(), "m", [], ChatParams(), mid, {})]
    row = _row(engine, mid)
    assert (row.content, row.reasoning, row.reasoning_ms) == ("ສະບາຍດີ ທ່ານສະບາຍດີບໍ່?", None, None)
    assert '"content": "ສະບາຍດີ ທ່ານສະບາຍດີບໍ່?"' in out[-1]  # the done event too


async def test_a_stopped_reply_keeps_its_thinking_as_thinking(client):
    from app.db import get_engine

    engine = get_engine()
    mid = _setup_rows(engine)
    fields = streaming._finish(
        engine, mid, "", "stopped", None, ChatEvent(), 0.0, None, None, _thinking("half a thought")
    )
    assert (fields["content"], fields["reasoning"]) == ("", "half a thought")


def _thinking(text):
    t = streaming.Thinking()
    t.add(text)
    return t


async def test_a_reply_stuck_in_a_loop_is_stopped_and_cut_back_to_one_copy(client):
    from app.db import get_engine
    from app.services.repetition import repeating_tail

    engine = get_engine()
    mid = _setup_rows(engine)
    piece = "ສະບາຍດີ! ມື້ນີ້ ດີ!}{ແລ້ວ"
    chunks = ["ສະບາຍດີທ່ານ. "] + [piece] * 200  # never ends by itself
    out = [c async for c in streaming.stream_reply(engine, SlowProvider(chunks), "m", [], ChatParams(), mid, {})]
    row = _row(engine, mid)
    assert row.status == "stopped" and row.error_code == "REPLY_REPEATING"
    assert row.content == "ສະບາຍດີທ່ານ. " + piece  # the loop cut back to one copy
    assert parse_sse(out[-1])[0][0] == "done"  # a stopped answer, not an error
    assert sum(c.startswith("event: delta") for c in out) < 40  # stopped early, not after 200 pieces
    # ordinary text, lists and short repeats are left alone
    assert repeating_tail("That is funny, " + "ha" * 30) is None
    assert repeating_tail("\n" * 500) is None
    assert repeating_tail("".join(f"{i}. item number {i}\n" for i in range(50))) is None


async def test_an_evaluation_answer_stuck_in_a_loop_is_cut_too():
    from app.services.evals import EvalRunner

    piece = "ດີ! ດີ! ສະບາຍດີ}{"
    text, _ms, _tps = await EvalRunner._answer(None, SlowProvider(["ແມ່ນ. "] + [piece] * 300), "m", "q")
    assert text == "ແມ່ນ. " + piece.strip()


def test_the_chat_list_follows_the_newest_message_not_other_changes(client):
    import time

    from app.db import get_engine

    first = client.post("/api/chats").json()["id"]
    second = client.post("/api/chats").json()["id"]
    with Session(get_engine()) as s:
        s.add(Message(chat_id=first, role="user", content="newest"))
        s.commit()
    time.sleep(0.01)
    client.patch(f"/api/chats/{second}", json={"title": "renamed"})  # a change, not a message
    chats = client.get("/api/chats").json()
    assert [c["id"] for c in chats][:2] == [first, second]
    assert chats[0]["last_message_at"] >= chats[1]["last_message_at"]
