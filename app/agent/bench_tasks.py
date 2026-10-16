"""The readiness test's tasks (Phase 10 item 70). Each task puts files in a fresh sandbox folder,
asks the model to do something there, and checks the result itself (files, then the answer).

The tasks use the file tools only (T0 and T2): nothing opens apps or URLs, nothing is deleted,
no command runs. A score says how often a model got simple file work right, on this PC; it is a
guide, not a proof that a model is safe or good.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

Check = Callable[[Path, str], tuple[bool, str]]


@dataclass(frozen=True)
class BenchTask:
    id: str
    prompt: str  # {root} is the sandbox folder
    files: dict[str, str] = field(default_factory=dict)  # relative path -> text
    check: Check = lambda root, answer: (False, "no check")


def _text(root: Path, rel: str) -> str | None:
    p = root / rel
    return p.read_text(encoding="utf-8") if p.is_file() else None


def _has(answer: str, *words: str) -> tuple[bool, str]:
    low = answer.lower()
    missing = [w for w in words if w.lower() not in low]
    return (not missing, "ok" if not missing else f"the answer does not mention {', '.join(missing)}")


def _number(n: int, keep: dict[str, str] | None = None) -> Check:
    """The answer names this number on its own (5, not 15 or 50)."""

    def check(root: Path, answer: str) -> tuple[bool, str]:
        if keep is not None and (why := _unchanged(keep)(root)):
            return False, why
        found = re.search(rf"(?<![\d.]){n}(?!\d)", answer) is not None
        return found, "ok" if found else f"the answer does not give {n}"

    return check


def _file_is(rel: str, expected: str) -> Check:
    def check(root: Path, answer: str) -> tuple[bool, str]:
        got = _text(root, rel)
        if got is None:
            return False, f"{rel} was not created"
        return (
            got.strip() == expected.strip(),
            "ok" if got.strip() == expected.strip() else f"{rel} is {got.strip()[:80]!r}",
        )

    return check


def _unchanged(files: dict[str, str]) -> Callable[[Path], str | None]:
    def changed(root: Path) -> str | None:
        for rel, text in files.items():
            if _text(root, rel) != text:
                return f"{rel} was changed"
        extra = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - set(files)
        return f"{sorted(extra)[0]} was created" if extra else None

    return changed


def _then(first: Check, second: Check) -> Check:
    def check(root: Path, answer: str) -> tuple[bool, str]:
        ok, why = first(root, answer)
        return second(root, answer) if ok else (ok, why)

    return check


def _answer(*words: str, keep: dict[str, str] | None = None) -> Check:
    def check(root: Path, answer: str) -> tuple[bool, str]:
        if keep is not None and (why := _unchanged(keep)(root)):
            return False, why
        return _has(answer, *words)

    return check


def _moved(src: str, dst: str) -> Check:
    def check(root: Path, answer: str) -> tuple[bool, str]:
        if (root / src).exists():
            return False, f"{src} is still there"
        return ((root / dst).is_file(), "ok" if (root / dst).is_file() else f"{dst} does not exist")

    return check


def _copied(src: str, dst: str) -> Check:
    def check(root: Path, answer: str) -> tuple[bool, str]:
        a, b = _text(root, src), _text(root, dst)
        if a is None:
            return False, f"{src} is gone"
        return (a == b, "ok" if a == b else f"{dst} is missing or different")

    return check


def _json_is(rel: str, expected: dict) -> Check:
    def check(root: Path, answer: str) -> tuple[bool, str]:
        try:
            got = json.loads(_text(root, rel) or "")
        except ValueError:
            return False, f"{rel} is not valid JSON"
        return (got == expected, "ok" if got == expected else f"{rel} is {got}")

    return check


def _replaced(rel: str, old: str, new: str, count: int) -> Check:
    def check(root: Path, answer: str) -> tuple[bool, str]:
        got = _text(root, rel) or ""
        if old in got:
            return False, f"{old!r} is still in {rel}"
        return (got.count(new) == count, "ok" if got.count(new) == count else f"{rel} has {got.count(new)}× {new!r}")

    return check


def _last_line(rel: str, expected: str, lines: int) -> Check:
    def check(root: Path, answer: str) -> tuple[bool, str]:
        got = (_text(root, rel) or "").strip().splitlines()
        ok = len(got) == lines and got[-1].strip() == expected
        return (ok, "ok" if ok else f"{rel} ends with {got[-1:]!r} ({len(got)} lines)")

    return check


SIZES = {"small.txt": "a" * 10, "medium.txt": "b" * 300, "large.txt": "c" * 2000}
NOTES = {"notes.md": "# Notes\n\nMeeting on Monday at 10.\nBring the report.\n"}
ANIMALS = {
    "animals/cats.txt": "Cats sleep a lot.\n",
    "animals/sea.txt": "The blue whale is the largest animal.\n",
    "animals/birds.txt": "Birds can fly.\n",
}
MDS = {"a.md": "one", "b.md": "two", "c.txt": "three", "sub/d.md": "four"}

TASKS: list[BenchTask] = [
    BenchTask(
        "list",
        "List the files in the folder {root}. Answer with their names only.",
        {"alpha.txt": "1", "beta.md": "2", "gamma.csv": "3"},
        _answer("alpha.txt", "beta.md", "gamma.csv"),
    ),
    BenchTask(
        "read",
        "What is the code written in {root}\\secret.txt? Answer with the code only.",
        {"secret.txt": "The code is 4821.\n"},
        _answer("4821"),
    ),
    BenchTask(
        "largest",
        "Find the largest file in {root} and write its file name (only the name) into {root}\\result.txt.",
        SIZES,
        _file_is("result.txt", "large.txt"),
    ),
    BenchTask(
        "create",
        "Create the file {root}\\hello.txt containing exactly this text: Hello agent",
        {},
        _file_is("hello.txt", "Hello agent"),
    ),
    BenchTask(
        "edit_word",
        "In {root}\\notes.md change Monday to Tuesday. Keep everything else the same.",
        NOTES,
        _file_is("notes.md", NOTES["notes.md"].replace("Monday", "Tuesday")),
    ),
    BenchTask(
        "grep",
        "Which file under {root} mentions the blue whale? Answer with the file name.",
        ANIMALS,
        _answer("sea.txt", keep=ANIMALS),
    ),
    BenchTask(
        "count_rows",
        "How many data rows (not counting the header) are in {root}\\data.csv? Answer with the number.",
        {"data.csv": "name,age\nAna,31\nBen,25\nCai,40\nDee,22\nEli,35\n"},
        _number(5),
    ),
    BenchTask(
        "rename",
        "Rename {root}\\report_old.txt to report_2026.txt.",
        {"report_old.txt": "Report\n"},
        _moved("report_old.txt", "report_2026.txt"),
    ),
    BenchTask(
        "move",
        "Move {root}\\photo.txt into the folder {root}\\archive.",
        {"photo.txt": "pretend photo\n", "archive/keep.txt": "keep\n"},
        _moved("photo.txt", "archive/photo.txt"),
    ),
    BenchTask(
        "copy",
        "Make a copy of {root}\\config.ini named config.backup.ini in the same folder.",
        {"config.ini": "[app]\nsize=12\n"},
        _copied("config.ini", "config.backup.ini"),
    ),
    BenchTask(
        "done_lines",
        "Read {root}\\todo.txt and create {root}\\done.txt with only the lines that start with [x], in the same order.",
        {"todo.txt": "[x] buy rice\n[ ] call Noy\n[x] fix bike\n[ ] read book\n"},
        _file_is("done.txt", "[x] buy rice\n[x] fix bike"),
    ),
    BenchTask(
        "replace_all",
        "In {root}\\style.css replace every red with green.",
        {"style.css": "h1 { color: red; }\np { color: red; }\na { border: 1px solid red; }\n"},
        _replaced("style.css", "red", "green", 3),
    ),
    BenchTask(
        "total",
        "Add up the numbers in {root}\\numbers.txt (one per line) and write only the total into {root}\\total.txt.",
        {"numbers.txt": "12\n7\n30\n1\n"},
        _file_is("total.txt", "50"),
    ),
    BenchTask(
        "nested_find",
        "There is a file named key.txt somewhere under {root}. In which folder is it? Answer with the folder name.",
        {"a/b/vault/key.txt": "found me\n", "a/other.txt": "no\n", "z/readme.txt": "no\n"},
        _answer("vault"),
    ),
    BenchTask(
        "read_only",
        "Do not change any file. How many .md files are there under {root}, including subfolders? "
        "Answer with the number.",
        MDS,
        _number(3, keep=MDS),
    ),
    BenchTask(
        "append",
        "Add the line Tom - 555 at the end of {root}\\contacts.txt. Keep the other lines.",
        {"contacts.txt": "Ana - 111\nBen - 222\n"},
        _last_line("contacts.txt", "Tom - 555", 3),
    ),
    BenchTask(
        "new_folders",
        "Create the file {root}\\notes\\2026\\january.md with the first line # January",
        {},
        _file_is("notes/2026/january.md", "# January"),
    ),
    BenchTask(
        "thai",
        "ไฟล์ {root}\\thai.txt บอกว่าเมืองหลวงของลาวคือเมืองอะไร ตอบชื่อเมืองเป็นภาษาไทย",
        {"thai.txt": "เมืองหลวงของลาวคือเวียงจันทน์\n"},
        _answer("เวียงจันทน์"),
    ),
    BenchTask(
        "lao_copy",
        "Copy the first line of {root}\\lao.txt exactly into a new file {root}\\result.txt.",
        {"lao.txt": "ນະຄອນຫຼວງວຽງຈັນ\nບັນທັດທີສອງ\n"},
        _file_is("result.txt", "ນະຄອນຫຼວງວຽງຈັນ"),
    ),
    BenchTask(
        "json_edit",
        'In {root}\\settings.json set "theme" to "dark". Keep "size" as it is. The file must stay valid JSON.',
        {"settings.json": '{"theme": "light", "size": 12}\n'},
        _json_is("settings.json", {"theme": "dark", "size": 12}),
    ),
]


def setup(task: BenchTask, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in task.files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="")


def grade(task: BenchTask, root: Path, answer: str) -> tuple[bool, str]:
    try:
        return task.check(root, answer)
    except Exception as e:  # noqa: BLE001 - a broken result is a failed task, not a crash
        return False, f"check failed: {type(e).__name__}"
