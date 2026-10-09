"""The data viewer: read-only pages of an AI's dataset files, search and problem flags."""

import json
from pathlib import Path

import pytest
from test_myai import _create, _not_admin  # noqa: F401  (fixture)


def _lines(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


def _conv(q: str, a: str) -> dict:
    return {
        "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
        "meta": {"source_kind": "human"},
    }


@pytest.fixture
def ai(client):
    ai = _create(client)
    folder = Path(ai["folder"])
    _lines(
        folder / "datasets/source/collected.jsonl",
        [
            _conv("ສະບາຍດີ", "ສະບາຍດີ ຍິນດີຕ້ອນຮັບ"),
            _conv("Hello", "Hi"),
            _conv("ສະບາຍດີ", "ສະບາຍດີ ຍິນດີຕ້ອນຮັບ"),  # duplicate of line 1
            "{not json",
            {"other": 1},
            {"messages": [{"role": "user", "content": "q only"}]},
            "",
            _conv("สวัสดี", "x" * 30_000),
        ],
    )
    _lines(folder / "datasets/train.jsonl", [_conv(f"q{i}", f"a{i}") for i in range(60)])
    return ai


def test_files_lists_the_split_then_the_sources(client, ai):
    files = client.get(f"/api/myai/{ai['id']}/dataset/view").json()["files"]
    assert [(f["name"], f["kind"]) for f in files] == [("train", "split"), ("collected.jsonl", "source")]


def test_rows_flag_problems_as_prepare_would(client, ai):
    r = client.get(f"/api/myai/{ai['id']}/dataset/view/collected.jsonl").json()
    assert r["total"] == 7 and r["matches"] == 7  # the blank line is not a record
    by_line = {row["line"]: row for row in r["rows"]}
    assert by_line[1]["problem"] is None and by_line[1]["meta"] == {"source_kind": "human"}
    assert by_line[3]["problem"] == "duplicate" and by_line[3]["duplicate_of"] == 1
    assert by_line[4]["problem"] == "invalid_json" and by_line[4]["raw"] == "{not json"
    assert by_line[5]["problem"] == "unrecognised"
    assert by_line[6]["problem"] == "no_final_answer"
    long = by_line[8]
    assert long["problem"] == "too_long" and long["truncated"] and len(long["messages"][1]["content"]) == 20_000
    assert r["problems"] == {"duplicate": 1, "invalid_json": 1, "unrecognised": 1, "no_final_answer": 1, "too_long": 1}
    only = client.get(f"/api/myai/{ai['id']}/dataset/view/collected.jsonl", params={"problems": True}).json()
    assert [row["line"] for row in only["rows"]] == [3, 4, 5, 6, 8] and only["matches"] == 5


def test_search_finds_lao_and_thai_and_pages_have_no_gaps(client, ai):
    url = f"/api/myai/{ai['id']}/dataset/view"
    lao = client.get(f"{url}/collected.jsonl", params={"q": "ຍິນດີ"}).json()
    assert [row["line"] for row in lao["rows"]] == [1, 3]
    assert client.get(f"{url}/collected.jsonl", params={"q": "HELLO"}).json()["matches"] == 1
    assert client.get(f"{url}/collected.jsonl", params={"q": "สวัสดี"}).json()["matches"] == 1
    seen = []
    for offset in range(0, 60, 25):
        page = client.get(f"{url}/train", params={"offset": offset, "limit": 25}).json()
        assert page["total"] == 60
        seen += [row["line"] for row in page["rows"]]
    assert seen == list(range(1, 61))


def test_only_dataset_files_can_be_read(client, ai):
    url = f"/api/myai/{ai['id']}/dataset/view"
    for bad in ("..%5Cai.json", "ai.json", "card.json", "test"):
        assert client.get(f"{url}/{bad}").status_code in (400, 404)
    assert client.get(f"{url}/test").json()["error"]["code"] == "DATASET_FILE_MISSING"
    assert client.get(f"{url}/train", params={"limit": 1000}).status_code == 422
    before = (Path(ai["folder"]) / "datasets/train.jsonl").read_bytes()
    client.get(f"{url}/train", params={"q": "q1"})
    assert (Path(ai["folder"]) / "datasets/train.jsonl").read_bytes() == before
