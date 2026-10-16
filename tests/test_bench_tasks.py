"""The readiness test's tasks check what they claim: a correct solution passes, doing nothing fails."""

import json
from pathlib import Path

import pytest

from app.agent.bench_tasks import TASKS, grade, setup


def write(root: Path, rel: str, text: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text, encoding="utf-8")


def edit(root: Path, rel: str, old: str, new: str) -> None:
    p = root / rel
    p.write_text(p.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


# a correct solution for each task: change the sandbox as asked, return the answer
SOLUTIONS = {
    "list": lambda r: "alpha.txt, beta.md, gamma.csv",
    "read": lambda r: "4821",
    "largest": lambda r: write(r, "result.txt", "large.txt") or "done",
    "create": lambda r: write(r, "hello.txt", "Hello agent") or "done",
    "edit_word": lambda r: edit(r, "notes.md", "Monday", "Tuesday") or "done",
    "grep": lambda r: "It is in sea.txt.",
    "count_rows": lambda r: "There are 5 rows.",
    "rename": lambda r: (r / "report_old.txt").rename(r / "report_2026.txt") and "done",
    "move": lambda r: (r / "photo.txt").rename(r / "archive" / "photo.txt") and "done",
    "copy": lambda r: write(r, "config.backup.ini", (r / "config.ini").read_text(encoding="utf-8")) or "done",
    "done_lines": lambda r: write(r, "done.txt", "[x] buy rice\n[x] fix bike\n") or "done",
    "replace_all": lambda r: edit(r, "style.css", "red", "green") or "done",
    "total": lambda r: write(r, "total.txt", "50\n") or "done",
    "nested_find": lambda r: "In the folder vault.",
    "read_only": lambda r: "3",
    "append": lambda r: write(r, "contacts.txt", "Ana - 111\nBen - 222\nTom - 555\n") or "done",
    "new_folders": lambda r: write(r, "notes/2026/january.md", "# January\n") or "done",
    "thai": lambda r: "เวียงจันทน์",
    "lao_copy": lambda r: write(r, "result.txt", "ນະຄອນຫຼວງວຽງຈັນ\n") or "done",
    "json_edit": lambda r: write(r, "settings.json", json.dumps({"theme": "dark", "size": 12})) or "done",
}


def test_there_are_twenty_tasks_each_with_a_solution():
    assert len(TASKS) == 20 and len({t.id for t in TASKS}) == 20
    assert {t.id for t in TASKS} == set(SOLUTIONS)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_a_correct_solution_passes_and_doing_nothing_fails(task, tmp_path):
    done, idle = tmp_path / "done", tmp_path / "idle"
    setup(task, done)
    setup(task, idle)
    answer = SOLUTIONS[task.id](done)
    assert grade(task, done, answer) == (True, "ok")
    ok, why = grade(task, idle, "I am not sure.")
    assert not ok and why != "ok"


def test_read_only_tasks_fail_when_a_file_was_changed(tmp_path):
    task = next(t for t in TASKS if t.id == "read_only")
    setup(task, tmp_path)
    (tmp_path / "a.md").write_text("changed", encoding="utf-8")
    assert grade(task, tmp_path, "3") == (False, "a.md was changed")


def test_numbers_must_stand_alone(tmp_path):
    task = next(t for t in TASKS if t.id == "count_rows")
    setup(task, tmp_path)
    assert grade(task, tmp_path, "There are 15 rows")[0] is False
    assert grade(task, tmp_path, "5.")[0] is True
