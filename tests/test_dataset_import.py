"""Training data typed in by hand or imported from Excel / CSV / JSONL, and its checks."""

import json
from pathlib import Path

from app.services import dataset_import
from tests.test_myai import _create
from tests.test_office_files import SS_NS, office


def _import(client, ai, data: bytes, filename: str, **params):
    r = client.post(f"/api/myai/{ai['id']}/dataset/import", params={"filename": filename, **params}, content=data)
    return r.json()


def test_csv_preview_guesses_columns_then_saves_rows_that_pass(client):
    ai = _create(client)
    text = (
        "id;Question;Answer\n"
        "1;ສະບາຍດີ;ສະບາຍດີ ມີຫຍັງໃຫ້ຊ່ວຍບໍ່\n"
        "2;สวัสดี;สวัสดีครับ\n"
        "3;Hello;Hi there\n"
        "4;  ສະບາຍດີ ;ຊ້ຳ\n"  # the same question (spaces and case do not count)
        "5;ບໍ່ມີຄຳຕອບ;\n"
    )
    preview = _import(client, ai, text.encode("utf-8"), "faq.csv")
    assert preview["kind"] == "table" and preview["columns"] == ["id", "Question", "Answer"]
    assert preview["guess"] == {"question": 1, "answer": 2} and preview["total"] == 5
    assert len(preview["sample"]) == 5 and "report" not in preview

    checked = _import(client, ai, text.encode("utf-8"), "faq.csv", question=1, answer=2)
    report = checked["report"]
    assert report["ok"] == 3 and report["languages"] == {"lo": 1, "th": 1, "en": 1, "other": 0}
    assert report["counts"]["duplicate_file"] == 1 and report["counts"]["empty"] == 1
    assert {"row": 4, "problem": "duplicate_file", "of": 1} in report["problems"]
    assert "saved" not in checked
    assert not (Path(ai["folder"]) / "datasets/source/import-faq.jsonl").exists()

    saved = _import(client, ai, text.encode("utf-8"), "faq.csv", question=1, answer=2, save=True)
    assert saved["saved"] == 3 and saved["file"] == "import-faq.jsonl"
    assert saved["summary"]["files"][0]["records"] == 3
    line = json.loads(
        (Path(ai["folder"]) / "datasets/source/import-faq.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert line["messages"] == [
        {"role": "user", "content": "ສະບາຍດີ"},
        {"role": "assistant", "content": "ສະບາຍດີ ມີຫຍັງໃຫ້ຊ່ວຍບໍ່"},
    ]
    assert line["meta"]["source_file"] == "faq.csv"
    # the same file again: every question is already in the data
    again = _import(client, ai, text.encode("utf-8"), "faq.csv", question=1, answer=2, save=True)
    assert again["report"]["ok"] == 0 and again["report"]["counts"]["duplicate_data"] == 4 and "saved" not in again


def test_xlsx_first_sheet_and_long_answers(client):
    ai = _create(client)
    long = "ກ" * 1200  # about 600 tokens: over a 512 training length
    data = office(
        {
            "xl/workbook.xml": f"<workbook {SS_NS}><sheets><sheet name='S' sheetId='1'/></sheets></workbook>",
            "xl/worksheets/sheet1.xml": f"<worksheet {SS_NS}><sheetData>"
            '<row r="1"><c r="A1" t="inlineStr"><is><t>q</t></is></c>'
            '<c r="B1" t="inlineStr"><is><t>a</t></is></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>ຖາມ</t></is></c>'
            f'<c r="B2" t="inlineStr"><is><t>{long}</t></is></c></row>'
            "</sheetData></worksheet>",
        }
    )
    out = _import(client, ai, data, "data.xlsx", question=0, answer=1)
    assert out["columns"] == ["q", "a"] and out["report"]["ok"] == 1
    assert out["report"]["counts"]["long"] == 1
    assert (
        _import(client, ai, data, "data.xlsx", question=0, answer=1, max_seq_length=1024)["report"]["counts"]["long"]
        == 0
    )


def test_jsonl_conversations_and_flat_objects(client):
    ai = _create(client)
    convo = {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]}
    bad = {"messages": [{"role": "user", "content": "only a question"}]}
    data = (json.dumps(convo) + "\n" + json.dumps(bad) + "\n").encode()
    out = _import(client, ai, data, "chat.jsonl")
    assert out["kind"] == "messages" and out["report"]["ok"] == 1 and out["report"]["counts"]["invalid"] == 1

    flat = (json.dumps({"instruction": "x", "output": "y"}) + "\n").encode()
    preview = _import(client, ai, flat, "flat.jsonl")
    assert preview["columns"] == ["instruction", "output"] and preview["guess"] == {"question": 0, "answer": 1}
    assert _import(client, ai, b"not json\n", "x.jsonl")["error"]["code"] == "DATASET_INVALID"


def test_import_refuses_other_files_names_and_same_columns(client):
    ai = _create(client)
    assert _import(client, ai, b"x", "a.exe")["error"]["code"] == "FILE_TYPE_NOT_SUPPORTED"
    assert _import(client, ai, b"a,b\n1,2\n", "a.csv", question=0, answer=0)["error"]["code"] == "INVALID_PARAM"
    assert dataset_import.safe_name("../../ຂໍ້ມູນ ລາວ.csv") == "import-file.jsonl"
    assert dataset_import.safe_name("my data (1).xlsx") == "import-my-data-1.jsonl"


def test_manual_records_and_check(client):
    ai = _create(client)
    record = {
        "messages": [{"role": "user", "content": "ລາຄາເທົ່າໃດ"}, {"role": "assistant", "content": "100 ກີບ"}],
        "file": "manual.jsonl",
    }
    check = client.post(f"/api/myai/{ai['id']}/dataset/check", json={"messages": record["messages"]}).json()
    assert check["ok"] == 1 and check["languages"]["lo"] == 1 and "keep" not in check
    summary = client.post(f"/api/myai/{ai['id']}/dataset/records", json=record).json()
    assert summary["files"][0]["name"] == "manual.jsonl"
    again = client.post(f"/api/myai/{ai['id']}/dataset/check", json={"messages": record["messages"]}).json()
    assert again["ok"] == 0 and again["counts"]["duplicate_data"] == 1
    other = {**record, "file": "../ai.json"}
    assert client.post(f"/api/myai/{ai['id']}/dataset/records", json=other).status_code == 422


def test_language():
    assert dataset_import.language("ສະບາຍດີ hello") == "lo"
    assert dataset_import.language("ສະບາຍດີ") == "lo" and dataset_import.language("สวัสดีครับ") == "th"
    assert dataset_import.language("Hello") == "en" and dataset_import.language("123 !") == "other"


def test_new_data_since_a_run(client):
    ai = _create(client)
    folder = Path(ai["folder"])
    run_dir = folder / "training/run-001"
    run_dir.mkdir(parents=True)
    train = folder / "datasets/train.jsonl"
    pair = lambda q: {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": "a"}]}  # noqa: E731
    train.write_text("\n".join(json.dumps(pair(q)) for q in ("one", "two")) + "\n", encoding="utf-8")
    dataset_import.write_seen(folder, run_dir)
    for q in ("One ", "two", "three"):
        client.post(f"/api/myai/{ai['id']}/dataset/records", json=pair(q))
    url = f"/api/myai/{ai['id']}/runs/run-001/new-data"
    assert client.get(url).json() == {"known": True, "total": 3, "new": 1, "seen": 2}
    assert client.get(f"/api/myai/{ai['id']}/runs/..%5Cx/new-data").status_code == 404

    # an older run without seen.json: known only while datasets/train.jsonl is the file it used
    (run_dir / "seen.json").unlink()
    import hashlib

    sha = hashlib.sha256(train.read_bytes()).hexdigest()
    (run_dir / "config.json").write_text(json.dumps({"data_snapshot": {"train.jsonl": {"sha256": sha}}}))
    assert client.get(url).json()["new"] == 1
    train.write_text(json.dumps(pair("other")) + "\n", encoding="utf-8")
    assert client.get(url).json() == {"known": False, "total": 3}


def test_a_source_row_is_edited_or_deleted_in_place(client):
    ai = _create(client)
    rec = lambda q, a: {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}  # noqa: E731
    for q in ("one", "two", "three"):
        client.post(f"/api/myai/{ai['id']}/dataset/records", json={**rec(q, "a"), "file": "manual.jsonl"})
    url = f"/api/myai/{ai['id']}/dataset/view/manual.jsonl"
    fixed = rec("two", "ສອງ")["messages"]
    body = {"original": rec("two", "a")["messages"], "messages": fixed}
    assert client.put(f"{url}/2", json=body).json()["records"] == 3
    rows = client.get(url).json()["rows"]
    assert rows[1]["messages"] == fixed and rows[1]["meta"]["source_kind"] == "human" and rows[1]["meta"]["edited_at"]
    # the row changed meanwhile (or another line): refused, nothing written
    assert client.put(f"{url}/2", json=body).json()["error"]["code"] == "DATASET_ROW_CHANGED"
    assert client.put(f"{url}/9", json=body).json()["error"]["code"] == "DATASET_ROW_CHANGED"
    out = client.post(f"{url}/1/delete", json={"original": rec("one", "a")["messages"]}).json()
    assert out["records"] == 2
    assert [r["messages"][0]["content"] for r in client.get(url).json()["rows"]] == ["two", "three"]
    # the prepared split is never changed here
    split = Path(ai["folder"]) / "datasets/train.jsonl"
    split.write_text(json.dumps(rec("x", "y")) + "\n", encoding="utf-8")
    view = f"/api/myai/{ai['id']}/dataset/view/train/1/delete"
    assert client.post(view, json={"original": rec("x", "y")["messages"]}).json()["error"]["code"] == "DATASET_INVALID"


def test_long_rows_are_judged_against_the_last_training_length(client):
    ai = _create(client)
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "ກ" * 1500}]  # about 750 tokens
    check = lambda: client.post(f"/api/myai/{ai['id']}/dataset/check", json={"messages": msgs}).json()  # noqa: E731
    assert check()["max_seq_length"] == 512 and check()["counts"]["long"] == 1
    run = Path(ai["folder"]) / "training/run-001"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"max_seq_length": 1024}), encoding="utf-8")
    assert check()["max_seq_length"] == 1024 and check()["counts"]["long"] == 0


def test_the_data_viewer_filters_rows_by_the_language_of_the_answer(client):
    ai = _create(client)
    for q, a in (("q1", "ສະບາຍດີ"), ("q2", "สวัสดีครับ"), ("q3", "Hello"), ("q4", "ຂອບໃຈ")):
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        client.post(f"/api/myai/{ai['id']}/dataset/records", json={"messages": msgs, "file": "manual.jsonl"})
    url = f"/api/myai/{ai['id']}/dataset/view/manual.jsonl"
    lines = lambda lang: [r["line"] for r in client.get(url, params={"lang": lang}).json()["rows"]]  # noqa: E731
    assert lines("lo") == [1, 4] and lines("th") == [2] and lines("en") == [3] and len(lines("")) == 4
    assert client.get(url, params={"lang": "xx"}).status_code == 422


def test_the_datas_health_counts_languages_lengths_repeats_and_short_answers(client):
    ai = _create(client)
    for q, a in [("ລາຄາເທົ່າໃດ", "100 ກີບ"), ("ລາຄາເທົ່າໃດ ", "ຮ້ອຍກີບ"), ("ລາຄາເທົ່າໃດບໍ", "100"),
                 ("AI คืออะไร", "ปัญญาประดิษฐ์ " * 30), ("hi", "ok")]:  # fmt: skip
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        client.post(f"/api/myai/{ai['id']}/dataset/records", json={"messages": msgs, "file": "manual.jsonl"})
    h = client.get(f"/api/myai/{ai['id']}/dataset/health").json()
    assert h["rows"] == 5 and h["files"] == {"manual.jsonl": 5}
    assert h["languages"]["lo"] == 2 and h["languages"]["th"] == 1
    assert h["repeated"] == 1  # the same question with a space more
    assert h["short"]["count"] == 2  # "100" and "ok"
    assert h["lengths"]["201–500"] == 1
    assert {t["code"] for t in h["tips"]} >= {"few_rows", "few_lao", "repeats", "short"}


def test_remove_repeats_keeps_the_first_of_each_same_conversation(client):
    ai = _create(client)
    rows = [("manual.jsonl", "ລາຄາ", "100 ກີບ"), ("manual.jsonl", "ລາຄາ ", "100  ກີບ"), ("manual.jsonl", "ລາຄາ", "ຮ້ອຍກີບ"),
            ("collected.jsonl", "ລາຄາ", "100 ກີບ"), ("collected.jsonl", "hi", "hello")]  # fmt: skip
    for file, q, a in rows:
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        client.post(f"/api/myai/{ai['id']}/dataset/records", json={"messages": msgs, "file": file})
    assert client.get(f"/api/myai/{ai['id']}/dataset/health").json()["duplicates"] == 2
    out = client.post(f"/api/myai/{ai['id']}/dataset/dedupe").json()
    # collected.jsonl comes first by name, so its copy is the one kept
    assert out["removed"] == 2
    assert {f["name"]: f["records"] for f in out["summary"]["files"]} == {"collected.jsonl": 2, "manual.jsonl": 1}
    assert client.get(f"/api/myai/{ai['id']}/dataset/health").json()["duplicates"] == 0
    assert client.post(f"/api/myai/{ai['id']}/dataset/dedupe").json()["removed"] == 0


def test_the_data_is_exported_as_jsonl_or_csv_and_imports_again(client):
    ai = _create(client)
    msgs = [{"role": "system", "content": "ຕອບເປັນລາວ"}, {"role": "user", "content": "ລາຄາ, ເທົ່າໃດ"},
            {"role": "assistant", "content": "100 ກີບ"}]  # fmt: skip
    client.post(f"/api/myai/{ai['id']}/dataset/records", json={"messages": msgs, "file": "manual.jsonl"})
    jsonl = client.get(f"/api/myai/{ai['id']}/dataset/export", params={"format": "jsonl"})
    assert jsonl.headers["content-disposition"].endswith('.jsonl"')
    record = json.loads(jsonl.text.splitlines()[0])
    assert record["messages"] == msgs and record["meta"]["file"] == "manual.jsonl"
    csv_text = client.get(f"/api/myai/{ai['id']}/dataset/export", params={"format": "csv"}).content.decode("utf-8")
    assert csv_text.startswith("﻿system,question,answer,file") and '"ລາຄາ, ເທົ່າໃດ"' in csv_text
    # back in through Import a file: the same conversation (already there, so it is a repeat)
    out = _import(client, ai, csv_text.encode("utf-8"), "data.csv", question=1, answer=2, system=0)
    assert out["report"]["counts"]["duplicate_data"] == 1


def test_changes_to_many_rows_are_copied_first_and_can_be_undone(client):
    ai = _create(client)
    for q, a in [("ລາຄາ", "100 ກີບ"), ("ລາຄາ", "100 ກີບ"), ("hi", "hello")]:
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        client.post(f"/api/myai/{ai['id']}/dataset/records", json={"messages": msgs, "file": "manual.jsonl"})
    url = f"/api/myai/{ai['id']}/dataset"
    out = client.post(f"{url}/dedupe").json()
    assert out["removed"] == 1 and out["backup"].endswith("-dedupe")
    assert client.post(f"{url}/dedupe").json() == {"removed": 0, "backup": None, "summary": out["summary"]}
    client.delete(f"{url}/files/manual.jsonl")
    backups = client.get(f"{url}/backups").json()
    assert [(b["reason"], b["rows"]) for b in backups] == [("remove_file", 2), ("dedupe", 3)]

    # Undo the repeats removal: the 3 rows come back, and the state before the undo is kept too
    undone = client.post(f"{url}/backups/{out['backup']}/restore").json()
    assert {f["name"]: f["records"] for f in undone["summary"]["files"]} == {"manual.jsonl": 3}
    assert undone["backup"] is None  # nothing was there to copy (the file had been removed)
    assert client.post(f"{url}/backups/20990101-000000-000000-dedupe/restore").status_code == 404
    assert client.post(f"{url}/backups/..%2Fsource/restore").status_code in (404, 422)


def test_only_the_newest_copies_are_kept(tmp_path):
    from app.services import data_backups
    from app.services.myai import SOURCE_DIR

    (tmp_path / SOURCE_DIR).mkdir(parents=True)
    (tmp_path / SOURCE_DIR / "a.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
    names = [data_backups.take(tmp_path, "dedupe") for _ in range(data_backups.KEEP + 2)]
    assert [b["name"] for b in data_backups.list_all(tmp_path)] == names[::-1][: data_backups.KEEP]
