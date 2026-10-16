"""edit_file (Phase 10 item 72, threat model T-14): change part of a file the model read."""

import hashlib
from pathlib import Path

import pytest

from app.agent import config as agent_config
from app.agent.tools import REGISTRY, ToolContext
from app.errors import AppError

TEXT = "title: Old\nbody one\nbody two\nbody one\n"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "root"
    r.mkdir()
    (r / "notes.md").write_text(TEXT, encoding="utf-8", newline="")
    return r


def ctx(root: Path, read: dict | None = None, **kw) -> ToolContext:
    return ToolContext(agent_config.AgentConfig(enabled=True, roots=[str(root)]), [], "chat", read_hashes=read, **kw)


async def read_first(root: Path, hashes: dict) -> None:
    await REGISTRY["read_text_file"].run({"path": str(root / "notes.md")}, ctx(root, hashes))


def edit_args(root, old, new, replace_all=False):
    return {"path": str(root / "notes.md"), "old_text": old, "new_text": new, "replace_all": replace_all}


def code(fn, *a) -> str:
    with pytest.raises(AppError) as e:
        fn(*a)
    return e.value.code


async def test_reading_records_the_hash_and_an_edit_shows_a_diff(root):
    hashes: dict = {}
    await read_first(root, hashes)
    real = str((root / "notes.md").resolve())
    assert hashes[real] == hashlib.sha256(TEXT.encode()).hexdigest()
    tool = REGISTRY["edit_file"]
    p = tool.preview(edit_args(root, "title: Old", "title: New"), ctx(root, hashes))
    assert p["overwrite"] is True and p["replacements"] == 1
    assert "-title: Old" in p["diff"] and "+title: New" in p["diff"]
    out = await tool.run(edit_args(root, "title: Old", "title: New"), ctx(root, hashes, approved_preview=p))
    assert "1 replacement" in out
    assert (root / "notes.md").read_text(encoding="utf-8").startswith("title: New\n")
    # the model knows the new content: a second edit needs no new read
    tool.preview(edit_args(root, "body two", "body 2"), ctx(root, hashes))


def test_a_file_not_read_in_this_turn_is_refused(root):
    tool = REGISTRY["edit_file"]
    assert code(tool.preview, edit_args(root, "body two", "x"), ctx(root, {})) == "EDIT_NOT_READ"
    assert code(tool.preview, edit_args(root, "body two", "x"), ctx(root, None)) == "EDIT_NOT_READ"


async def test_a_file_changed_since_it_was_read_is_refused(root):
    hashes: dict = {}
    await read_first(root, hashes)
    (root / "notes.md").write_text(TEXT + "added by someone\n", encoding="utf-8")
    stale = code(REGISTRY["edit_file"].preview, edit_args(root, "body two", "x"), ctx(root, hashes))
    assert stale == "EDIT_FILE_CHANGED"


async def test_old_text_must_match_once_unless_replace_all(root):
    hashes: dict = {}
    await read_first(root, hashes)
    tool = REGISTRY["edit_file"]
    assert code(tool.preview, edit_args(root, "not there", "x"), ctx(root, hashes)) == "EDIT_NO_MATCH"
    with pytest.raises(AppError) as e:
        tool.preview(edit_args(root, "body one", "x"), ctx(root, hashes))
    assert (e.value.code, e.value.params["count"]) == ("EDIT_AMBIGUOUS", 2)
    p = tool.preview(edit_args(root, "body one", "BODY", True), ctx(root, hashes))
    assert p["replacements"] == 2
    await tool.run(edit_args(root, "body one", "BODY", True), ctx(root, hashes, approved_preview=p))
    assert (root / "notes.md").read_text(encoding="utf-8").count("BODY") == 2


async def test_a_change_after_the_approval_is_refused(root):
    hashes: dict = {}
    await read_first(root, hashes)
    tool = REGISTRY["edit_file"]
    p = tool.preview(edit_args(root, "body two", "x"), ctx(root, hashes))
    with pytest.raises(AppError) as e:
        await tool.run(edit_args(root, "body two", "something else"), ctx(root, hashes, approved_preview=p))
    assert e.value.code == "CHANGED_SINCE_APPROVAL"


async def test_files_that_are_not_utf8_text_are_not_edited(root):
    (root / "old.txt").write_bytes("caf\xe9 menu\n".encode("cp1252"))
    hashes: dict = {}
    await REGISTRY["read_text_file"].run({"path": str(root / "old.txt")}, ctx(root, hashes))
    args = {"path": str(root / "old.txt"), "old_text": "menu", "new_text": "x", "replace_all": False}
    assert code(REGISTRY["edit_file"].preview, args, ctx(root, hashes)) == "FILE_NOT_UTF8"


def test_it_is_t2_and_outside_the_roots_is_refused(root, tmp_path):
    tool = REGISTRY["edit_file"]
    assert tool.tier == "T2"
    (tmp_path / "out.md").write_text("x", encoding="utf-8")
    args = {"path": str(tmp_path / "out.md"), "old_text": "x", "new_text": "y", "replace_all": False}
    with pytest.raises(AppError) as e:
        tool.preview(args, ctx(root, {}))
    assert e.value.params.get("reason") == "outside_roots"


async def test_through_the_loop_read_then_edit_asks_and_changes_the_file(client, root):
    from sqlmodel import Session

    from app.agent import config as cfgmod
    from app.db import get_engine
    from tests.test_agent_core import FakeProvider, call, drive, setup

    path = str(root / "notes.md")
    provider = FakeProvider(
        [
            call("read_text_file", {"path": path}),
            call("edit_file", {"path": path, "old_text": "title: Old", "new_text": "title: New"}),
            [],
        ]
    )
    run = setup(client, provider, dict(REGISTRY), policy_={"T0": "auto", "T2": "chat_folder"})
    with Session(get_engine()) as s:
        cfgmod.write(s, {"roots": [str(root)]}, [], root.parent / "data", elevated=False)

    def on_event(ev, data):
        if ev == "tool_pending":
            run.approvals.approve(data["id"], data["args_hash"])

    events = await drive(run, on_event)
    assert [e for e, _ in events].count("tool_pending") == 1  # the read was auto, the edit asked
    assert (root / "notes.md").read_text(encoding="utf-8").startswith("title: New")
