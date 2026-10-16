"""grep_files (Phase 10 item 71): search text inside files, inside the allowed folders only."""

import sys
from pathlib import Path

import pytest

from app.agent import builtin
from app.agent import config as agent_config
from app.agent.tools import REGISTRY, ToolContext
from app.errors import AppError
from tests.test_agent_tools import _junction


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "root"
    (r / "docs" / "deep").mkdir(parents=True)
    (r / "docs" / "notes.md").write_text("first line\nThe Budget is 500\nlast\n", encoding="utf-8")
    (r / "docs" / "deep" / "plan.txt").write_text("budget for ລາວ\n", encoding="utf-8")
    (r / "docs" / "image.bin").write_bytes(b"budget\x00\x01\x02")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_text("budget secret\n", encoding="utf-8")
    return r


def ctx(root: Path) -> ToolContext:
    return ToolContext(agent_config.AgentConfig(enabled=True, roots=[str(root)]), [], "chat")


async def grep(root, **args):
    tool = REGISTRY["grep_files"]
    full = {"folder": str(root), "names": "*", **args}
    tool.preview(full, ctx(root))
    return await tool.run(full, ctx(root))


async def test_finds_lines_case_insensitive_with_path_and_line_number(root):
    out = await grep(root, text="budget")
    assert "Found 2 lines" in out
    assert f"{root / 'docs' / 'notes.md'}:2: The Budget is 500" in out
    assert f"{root / 'docs' / 'deep' / 'plan.txt'}:1: budget for ລາວ" in out
    assert "image.bin" not in out  # binary files are skipped


async def test_names_limit_the_files_and_nothing_found_says_so(root):
    out = await grep(root, text="budget", names="*.md")
    assert "notes.md" in out and "plan.txt" not in out
    assert (await grep(root, text="no such words")).startswith("Searched")


async def test_large_files_are_skipped_and_results_are_capped(root, monkeypatch):
    big = root / "docs" / "big.txt"
    big.write_text("budget\n" * 10, encoding="utf-8")
    monkeypatch.setattr(builtin, "MAX_READ_BYTES", 50)
    assert "big.txt" not in await grep(root, text="budget")
    monkeypatch.setattr(builtin, "MAX_READ_BYTES", 1_000_000)
    monkeypatch.setattr(builtin, "MAX_MATCHES", 3)
    out = await grep(root, text="budget")
    assert out.count("budget") <= 4 and "stopped early" in out


def test_outside_the_roots_and_bad_names_are_refused(root):
    tool = REGISTRY["grep_files"]
    with pytest.raises(AppError) as e:
        tool.preview({"folder": str(root.parent / "outside"), "text": "x", "names": "*"}, ctx(root))
    assert e.value.params.get("reason") == "outside_roots"
    with pytest.raises(AppError) as e:
        tool.preview({"folder": str(root), "text": "x", "names": "..\\*"}, ctx(root))
    assert e.value.params.get("reason") == "name_only"
    with pytest.raises(AppError) as e:
        tool.preview({"folder": str(root), "text": "  ", "names": "*"}, ctx(root))
    assert e.value.params.get("reason") == "empty"


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
async def test_a_junction_out_of_the_root_is_not_followed(root):
    _junction(root / "jump", root.parent / "outside")
    assert "secret" not in await grep(root, text="budget")


def test_it_is_t0_and_offered_to_the_model():
    tool = REGISTRY["grep_files"]
    assert tool.tier == "T0"
    assert tool.spec()["function"]["parameters"]["required"] == ["folder", "text"]
