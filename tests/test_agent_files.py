"""T2 file tools and delete to the Recycle Bin (Phase 6 step 4)."""

import sys
from pathlib import Path

import pytest
from sqlmodel import Session

from app.agent import config as agent_config
from app.agent import files
from app.agent.tools import REGISTRY, ToolContext
from app.errors import AppError
from app.models import Chat
from tests.test_agent_core import FakeProvider, call, drive, rows, setup
from tests.test_agent_tools import _junction


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "root"
    (r / "docs").mkdir(parents=True)
    (r / "docs" / "a.txt").write_bytes(b"hello\nworld\n")
    (tmp_path / "outside").mkdir()
    return r


def ctx(root: Path, **kw) -> ToolContext:
    return ToolContext(agent_config.AgentConfig(enabled=True, roots=[str(root)]), [], "chat", **kw)


def code(fn, *a) -> str:
    with pytest.raises(AppError) as e:
        fn(*a)
    return e.value.params.get("reason") or e.value.code


async def test_create_file_makes_parents_inside_the_root_only(root):
    c = ctx(root)
    tool = REGISTRY["create_file"]
    target = root / "new" / "deep" / "note.txt"
    p = tool.preview({"path": str(target), "content": "ສະບາຍດີ\n"}, c)
    assert (p["overwrite"], p["folder"], p["diff"]) == (False, str(target.parent), "+ສະບາຍດີ\n")
    assert await tool.run({"path": str(target), "content": "ສະບາຍດີ\n"}, c) == f"Created {target} (22 bytes)."
    assert target.read_text(encoding="utf-8") == "ສະບາຍດີ\n"
    assert code(tool.preview, {"path": str(root / "docs" / "a.txt"), "content": "x"}, c) == "FILE_EXISTS"
    assert code(tool.preview, {"path": str(root.parent / "outside" / "x.txt"), "content": "x"}, c) == "outside_roots"


async def test_write_file_shows_a_diff_and_refuses_if_the_file_changed(root):
    tool = REGISTRY["write_file"]
    path = root / "docs" / "a.txt"
    args = {"path": str(path), "content": "hello\nthere\n"}
    approved = tool.preview(args, ctx(root))
    assert approved["overwrite"] is True and approved["folder"] == str(path.parent)
    assert "-world\n" in approved["diff"] and "+there\n" in approved["diff"]
    # The file changes after the user saw the diff: nothing is written.
    path.write_text("someone else's edit\n", encoding="utf-8")
    assert await acode(tool.run(args, ctx(root, approved_preview=approved))) == "CHANGED_SINCE_APPROVAL"
    assert path.read_text(encoding="utf-8") == "someone else's edit\n"
    fresh = tool.preview(args, ctx(root))
    assert await tool.run(args, ctx(root, approved_preview=fresh)) == f"Replaced {path} (12 bytes)."
    assert path.read_text(encoding="utf-8") == "hello\nthere\n"
    (root / "pic.png").write_bytes(b"\x89PNG\x00\x00")
    assert code(tool.preview, {"path": str(root / "pic.png"), "content": "x"}, ctx(root)) == "FILE_NOT_TEXT"


async def acode(coro) -> str:
    with pytest.raises(AppError) as e:
        await coro
    return e.value.params.get("reason") or e.value.code


async def test_copy_move_rename(root):
    c = ctx(root)
    await REGISTRY["copy"].run({"source": str(root / "docs"), "destination": str(root / "backup" / "docs")}, c)
    assert (root / "backup" / "docs" / "a.txt").read_text(encoding="utf-8") == "hello\nworld\n"
    p = REGISTRY["copy"].preview({"source": str(root / "docs"), "destination": str(root / "copy2")}, c)
    assert (p["items"], p["size_bytes"]) == (1, 12)
    assert (
        code(REGISTRY["copy"].preview, {"source": str(root / "docs"), "destination": str(root / "backup")}, c)
        == "FILE_EXISTS"
    )
    assert (
        code(REGISTRY["copy"].preview, {"source": str(root / "docs"), "destination": str(root / "docs" / "in")}, c)
        == "into_itself"
    )

    await REGISTRY["move"].run({"source": str(root / "backup"), "destination": str(root / "archive" / "old")}, c)
    assert not (root / "backup").exists() and (root / "archive" / "old" / "docs" / "a.txt").exists()

    await REGISTRY["rename"].run({"path": str(root / "docs" / "a.txt"), "new_name": "b.txt"}, c)
    assert (root / "docs" / "b.txt").exists() and not (root / "docs" / "a.txt").exists()
    for bad in ("..\\x.txt", "sub\\x.txt", "C:x", "con.txt", "x.txt "):
        with pytest.raises(AppError):
            REGISTRY["rename"].preview({"path": str(root / "docs" / "b.txt"), "new_name": bad}, c)
    assert code(REGISTRY["rename"].preview, {"path": str(root), "new_name": "other"}, c) == "is_root"
    assert (
        code(
            REGISTRY["move"].preview,
            {"source": str(root / "docs"), "destination": str(root.parent / "outside" / "d")},
            c,
        )
        == "outside_roots"
    )


@pytest.mark.skipif(sys.platform != "win32", reason="junctions")
def test_copy_refuses_folders_with_links(root):
    _junction(root / "docs" / "jump", root.parent / "outside")
    c = ctx(root)
    assert (
        code(REGISTRY["copy"].preview, {"source": str(root / "docs"), "destination": str(root / "x")}, c)
        == "FOLDER_HAS_LINKS"
    )
    assert code(REGISTRY["delete"].preview, {"path": str(root / "docs")}, c) == "FOLDER_HAS_LINKS"


async def test_delete_goes_to_the_recycle_bin_one_path_at_a_time(root, monkeypatch):
    import send2trash

    trashed = []
    monkeypatch.setattr(send2trash, "send2trash", trashed.append)
    c = ctx(root)
    tool = REGISTRY["delete"]
    assert tool.tier == "T3"
    p = tool.preview({"path": str(root / "docs")}, c)
    assert (p["path"], p["items"]) == (str(root / "docs"), 1)
    assert (
        await tool.run({"path": str(root / "docs")}, ctx(root, approved_preview=p))
        == f"Moved {root / 'docs'} to the Recycle Bin."
    )
    assert trashed == [str(root / "docs")]
    assert code(tool.preview, {"path": str(root)}, c) == "is_root"
    assert code(tool.preview, {"path": str(root / "docs" / "*.txt")}, c) == "invalid"
    # The folder grew after the dialog: refused.
    (root / "docs" / "more.txt").write_text("x", encoding="utf-8")
    assert (
        await acode(tool.run({"path": str(root / "docs")}, ctx(root, approved_preview=p))) == "CHANGED_SINCE_APPROVAL"
    )
    monkeypatch.setattr(files, "has_send2trash", lambda: False)
    assert code(tool.preview, {"path": str(root / "docs")}, c) == "AGENT_EXTRA_MISSING"
    assert tool.enabled(c.config) is False


async def test_granted_folder_skips_the_dialog_but_overwrite_and_delete_ask(client, root, monkeypatch):
    import send2trash

    monkeypatch.setattr(send2trash, "send2trash", lambda p: None)
    provider = FakeProvider(
        [
            call("create_file", {"path": str(root / "docs" / "new.txt"), "content": "x"}),
            call("write_file", {"path": str(root / "docs" / "a.txt"), "content": "y"}),
            call("delete", {"path": str(root / "docs" / "new.txt")}),
        ]
    )
    run = setup(client, provider, dict(REGISTRY), policy_={"T2": "chat_folder"})
    with Session(run.engine) as s:
        agent_config.write(s, {"roots": [str(root)]}, [], root.parent / "data", elevated=False)
        chat = s.get(Chat, run.chat_id)
        chat.agent_grants_json = f'{{"tools": [], "folders": [{str(root / "docs")!r}]}}'.replace("'", '"').replace(
            "\\", "\\\\"
        )
        s.add(chat)
        s.commit()
    asked = []
    await drive(run, lambda ev, d: ev == "tool_pending" and (asked.append(d["tool"]), run.approvals.deny(d["id"])))
    # create_file ran on the grant; after its result the turn is tainted, so the rest ask anyway.
    assert asked == ["write_file", "delete"]
    assert [(r.tool, r.status, r.decision) for r in rows(run)] == [
        ("create_file", "done", "policy"),
        ("write_file", "denied", "user"),
        ("delete", "denied", "user"),
    ]
    assert (root / "docs" / "a.txt").read_text(encoding="utf-8") == "hello\nworld\n"
