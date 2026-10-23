"""Phase 17 item 138: one written form for Lao spellings."""

import json

from training import lao_text, prepare


def test_the_two_letter_forms_become_the_single_letters():
    assert lao_text.normalize("ຫລາຍ") == "ຫຼາຍ"
    assert lao_text.normalize("ຫນ້າ") == "ໜ້າ"
    assert lao_text.normalize("ຫມາ") == "ໝາ"
    assert lao_text.normalize("ນໍາ") == "ນຳ"  # ໍ + າ -> ຳ
    assert lao_text.normalize("ສະບາຍ​ດີ") == "ສະບາຍດີ"
    assert lao_text.normalize("ສະບາຍດີ hello") == "ສະບາຍດີ hello"  # nothing else changes
    assert lao_text.changes("ຫລາຍ ຫນ້າ​") == 3


def test_prepare_counts_them_and_merges_records_that_differ_only_in_spelling(tmp_path):
    rows = [
        {"messages": [{"role": "user", "content": "ຫລາຍປານໃດ?"}, {"role": "assistant", "content": "ຫລາຍ"}]},
        {"messages": [{"role": "user", "content": "ຫຼາຍປານໃດ?"}, {"role": "assistant", "content": "ຫຼາຍ"}]},
    ]
    data = tmp_path / "d.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    out = prepare.prepare([data], [], 0.0, 0.0, 1, 8000)
    assert out["lao_normalized"] == {"on": True, "changes": 2}
    assert out["problems"] == {"duplicate": 1}
    assert out["parts"]["train"][0]["messages"][0]["content"] == "ຫຼາຍປານໃດ?"
    prepare.LAO_NORMALIZE = False
    try:
        off = prepare.prepare([data], [], 0.0, 0.0, 1, 8000)
    finally:
        prepare.LAO_NORMALIZE = True
    assert off["lao_normalized"] == {"on": False, "changes": 0} and len(off["parts"]["train"]) == 2
