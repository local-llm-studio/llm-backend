"""Snapshots and undo of T2 calls (Phase 10 item 73; threat model T-11, T-14)."""

from pathlib import Path

import pytest
from sqlmodel import Session, select

from app.agent import config as agent_config
from app.agent import paths, snapshots
from app.agent.tools import REGISTRY
from app.db import get_engine
from app.models import AgentSnapshot
from tests.test_agent_core import FakeProvider, call, drive, rows, setup


@pytest.fixture
def root(client, tmp_path: Path) -> Path:
    r = tmp_path / "root"
    r.mkdir()
    (r / "notes.md").write_text("old text\n", encoding="utf-8")
    state = client.app.state
    # the test folders live under the user's AppData (protected): let them through for this test
    state.agent_protected = [f for f in state.agent_protected if not paths.is_within(str(tmp_path), f)]
    return r


def snap_dir(client) -> Path:
    return client.app.state.cfg.data_dir / "agent" / "snapshots"


async def run_calls(client, root, *calls):
    provider = FakeProvider([*[call(name, args) for name, args in calls], []])
    run = setup(client, provider, dict(REGISTRY), policy_={"T0": "auto"}, snapshot_dir=snap_dir(client))
    run.protected = client.app.state.agent_protected
    with Session(get_engine()) as s:
        agent_config.write(s, {"roots": [str(root)]}, [], root.parent / "data", elevated=False)

    def approve(ev, data):
        if ev == "tool_pending":
            run.approvals.approve(data["id"], data["args_hash"])

    await drive(run, approve)
    return run


def undo(client, call_id):
    return client.post(f"/api/agent/calls/{call_id}/undo").json()


async def test_undo_a_write_puts_the_old_content_back_once(client, root):
    run = await run_calls(client, root, ("write_file", {"path": str(root / "notes.md"), "content": "new text\n"}))
    [row] = rows(run)
    assert (root / "notes.md").read_text(encoding="utf-8") == "new text\n"
    assert client.get("/api/agent/calls").json()["items"][0]["undo"] == "available"
    assert undo(client, row.id)["undone"] is True
    assert (root / "notes.md").read_text(encoding="utf-8") == "old text\n"
    assert undo(client, row.id)["error"]["code"] == "UNDO_ALREADY_DONE"
    assert client.get("/api/agent/calls").json()["items"][0]["undo"] == "undone"


async def test_undo_a_created_file_removes_it(client, root):
    run = await run_calls(client, root, ("create_file", {"path": str(root / "new.md"), "content": "hi"}))
    assert (root / "new.md").exists()
    undo(client, rows(run)[0].id)
    assert not (root / "new.md").exists()


async def test_undo_a_move_and_a_copy(client, root):
    run = await run_calls(
        client,
        root,
        ("move", {"source": str(root / "notes.md"), "destination": str(root / "moved.md")}),
        ("copy", {"source": str(root / "moved.md"), "destination": str(root / "copy.md")}),
    )
    move_call, copy_call = rows(run)
    undo(client, copy_call.id)
    assert not (root / "copy.md").exists()
    undo(client, move_call.id)
    assert (root / "notes.md").exists() and not (root / "moved.md").exists()


async def test_a_file_changed_since_is_not_undone(client, root):
    run = await run_calls(client, root, ("write_file", {"path": str(root / "notes.md"), "content": "agent\n"}))
    (root / "notes.md").write_text("the user changed it\n", encoding="utf-8")
    assert undo(client, rows(run)[0].id)["error"]["code"] == "UNDO_FILE_CHANGED"
    assert (root / "notes.md").read_text(encoding="utf-8") == "the user changed it\n"


async def test_a_path_no_longer_allowed_is_not_undone(client, root):
    run = await run_calls(client, root, ("write_file", {"path": str(root / "notes.md"), "content": "agent\n"}))
    with Session(get_engine()) as s:
        agent_config.write(s, {"roots": []}, [], root.parent / "data", elevated=False)
    assert undo(client, rows(run)[0].id)["error"]["code"] == "PATH_NOT_ALLOWED"


async def test_old_contents_are_pruned_beyond_the_limit(client, root):
    run = await run_calls(
        client,
        root,
        ("write_file", {"path": str(root / "notes.md"), "content": "one\n"}),
        ("write_file", {"path": str(root / "notes.md"), "content": "two\n"}),
    )
    first, second = rows(run)
    with Session(get_engine()) as s:
        assert snapshots.prune(s, snap_dir(client), limit=len("one\n")) == 1  # the oldest goes
    assert undo(client, first.id)["error"]["code"] == "UNDO_FILE_CHANGED"  # (and it is not the latest)
    assert undo(client, second.id)["undone"] is True
    with Session(get_engine()) as s:
        assert all(r.stored is None for r in s.exec(select(AgentSnapshot)))


def test_unknown_call_has_nothing_to_undo(client):
    assert undo(client, "nope")["error"]["code"] == "UNDO_NOT_AVAILABLE"


def test_message_cards_carry_the_undo_state(client):
    """chat_tree._tool_calls (the cards under an answer) adds the same state as the Activity list."""
    from app.agent import audit
    from app.models import Chat, Message, new_id
    from app.services import chat_tree

    with Session(get_engine()) as s:
        chat = Chat(title="t")
        s.add(chat)
        s.flush()
        msg = Message(chat_id=chat.id, role="assistant", content="x")
        s.add(msg)
        s.commit()
        chat_id, msg_id = chat.id, msg.id
    cid = audit.create(get_engine(), chat_id=chat_id, message_id=msg_id, tool="write_file", tier="T2")
    with Session(get_engine()) as s:
        s.add(AgentSnapshot(id=new_id(), call_id=cid, chat_id=chat_id, tool="write_file", kind="content", path="p"))
        s.commit()
        assert chat_tree._tool_calls(s, msg_id)[0]["undo"] == "available"
