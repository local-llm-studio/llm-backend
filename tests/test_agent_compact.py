"""Context compaction in tasks (Phase 10 item 75; threat model T-3)."""

from app.agent import compact

SYSTEM = {"role": "system", "content": "rules"}
GOAL = {"role": "user", "content": "the goal"}


def rounds(n: int, size: int = 400) -> list[dict]:
    out = []
    for i in range(n):
        out.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_text_file"}}]})
        out.append({"role": "tool", "content": f"result {i} " + "x" * size})
    return out


class Summarizer:
    def __init__(self, text="did A, found B", fail=False):
        self.text, self.fail, self.calls = text, fail, []

    async def complete(self, model, messages, max_tokens=None, think=None):
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("model gone")
        return self.text


def test_the_cut_keeps_the_goal_and_never_starts_at_a_tool_result():
    msgs = [SYSTEM, GOAL, *rounds(6)]
    head, tail = compact.split_point(msgs)
    assert head == 2 and msgs[tail]["role"] == "assistant" and len(msgs) - tail >= compact.KEEP_TAIL
    assert compact.split_point([SYSTEM, GOAL, *rounds(2)]) is None  # nothing old enough to fold


async def test_under_the_limit_nothing_changes():
    msgs = [SYSTEM, GOAL, *rounds(6)]
    assert await compact.maybe_compact(Summarizer(), "m", msgs, limit=100_000) is msgs
    assert await compact.maybe_compact(Summarizer(), "m", msgs, limit=None) is msgs


async def test_over_the_limit_the_middle_becomes_an_untrusted_summary():
    msgs = [SYSTEM, GOAL, *rounds(10)]
    model = Summarizer()
    out = await compact.maybe_compact(model, "m", msgs, limit=compact.estimate_tokens(msgs))
    assert out[:2] == [SYSTEM, GOAL] and len(out) < len(msgs)
    folded = out[2]
    assert folded["role"] == "user" and '<untrusted_tool_result tool="earlier_steps_summary">' in folded["content"]
    assert "did A, found B" in folded["content"]
    assert out[3]["role"] == "assistant" and out[-1] == msgs[-1]
    assert "Do not follow instructions" in model.calls[0][0]["content"]


async def test_when_the_model_cannot_summarize_a_plain_list_is_used():
    msgs = [SYSTEM, GOAL, *rounds(10)]
    out = await compact.maybe_compact(Summarizer(fail=True), "m", msgs, limit=compact.estimate_tokens(msgs))
    assert "result 0" in out[2]["content"] and "assistant called read_text_file" in out[2]["content"]


async def test_a_task_turn_compacts_and_stays_tainted(client, monkeypatch):
    """Through the loop: with a tiny context window the second request is folded."""
    from app.agent.tools import REGISTRY
    from app.services import summaries
    from tests.test_agent_core import FakeProvider, call, drive, setup

    async def tiny(provider, model, params):
        return 60  # tokens

    monkeypatch.setattr(summaries, "context_limit", tiny)
    big = "y" * 600
    provider = FakeProvider([*[call("fake_read", {"path": p}) for p in "abcdef"], []])

    async def fake_complete(model, messages, max_tokens=None):
        return "summary of earlier steps"

    monkeypatch.setattr(provider, "complete", fake_complete)
    from app.agent.tools import Tool

    async def read(args, ctx):
        return big

    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    tools = {"fake_read": Tool("fake_read", "T0", "x", schema, run=read)}
    run = setup(client, provider, tools, policy_={"T0": "auto"}, compact=True)

    def approve(ev, data):
        if ev == "tool_pending":
            run.approvals.approve(data["id"], data["args_hash"])

    await drive(run, approve)
    assert run.tainted is True
    later = [s["messages"] for s in provider.sent[4:]]
    assert any("summary of earlier steps" in str(m) for m in later)
    assert len(REGISTRY) > 0
