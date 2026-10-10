"""Voice Studio V3: the script bank (sentence lists, statistics, Lao approval)."""

from pathlib import Path

from test_voice_takes import _session, _take, _wav
from test_voices import _create

LAO = "# a comment\nສະບາຍດີ\n\nຂອບໃຈຫຼາຍໆ\nນ້ຳ ແມ່ນ ບໍ່?\n"


def _add(client, vid, text=LAO, **params):
    p = {"name": "everyday", "language": "lo", **params}
    return client.post(f"/api/voices/{vid}/scripts", params=p, content=text.encode("utf-8"))


def test_a_lao_list_from_elsewhere_needs_a_lao_reader(client):
    v = _create(client)
    items = _add(client, v["id"]).json()["items"]
    script = items[0]
    assert script["approved"] is False and script["source"] == "other"
    stats = script["stats"]
    assert stats["sentences"] == 3 and stats["chars_per_second"] == 10
    assert stats["reading_seconds"] == round(stats["characters"] / 10)
    assert (
        stats["tone_marks"]["U+0EC9"] == 1
        and stats["tone_marks"]["U+0EC8"] == 2
        and set(stats["tone_marks"]) == {"U+0EC8", "U+0EC9", "U+0ECA", "U+0ECB"}
    )
    r = client.post(f"/api/voices/{v['id']}/scripts/everyday/approve", json={"reviewer": "Noy"}).json()
    assert r["items"][0]["approved"] is True and r["items"][0]["approved_by"] == "Noy"
    mine = _add(client, v["id"], name="mine", written_by_me=True).json()["items"]
    assert next(s for s in mine if s["name"] == "mine")["approved_by"] == "me"
    thai = _add(client, v["id"], text="สวัสดีครับ\n", name="thai", language="th").json()["items"]
    assert next(s for s in thai if s["name"] == "thai")["approved"] is True  # only Lao needs the approval


def test_lists_are_kept_as_files_and_never_overwritten(client):
    v = _create(client)
    _add(client, v["id"])
    folder = Path(v["folder"]) / "scripts"
    assert (folder / "everyday.txt").read_text(encoding="utf-8") == "ສະບາຍດີ\nຂອບໃຈຫຼາຍໆ\nນ້ຳ ແມ່ນ ບໍ່?\n"
    assert _add(client, v["id"], text="ອື່ນ\n").status_code == 409
    for bad in ({"name": "../x"}, {"name": "a b"}, {"language": "fr"}):
        assert _add(client, v["id"], **bad).json()["error"]["code"] == "VOICE_SCRIPT_INVALID"
    assert (
        _add(client, v["id"], text="# only comments\n", name="empty").json()["error"]["code"] == "VOICE_SCRIPT_INVALID"
    )
    bad_utf8 = client.post(
        f"/api/voices/{v['id']}/scripts", params={"name": "b", "language": "lo"}, content=b"\xff\xfe\x00"
    )
    assert bad_utf8.json()["error"]["params"]["reason"] == "encoding"
    assert client.delete(f"/api/voices/{v['id']}/scripts/everyday").json()["items"] == []
    assert not (folder / "everyday.txt").exists()


def test_sentences_show_what_was_recorded_and_accepted(client, tmp_path):
    v = _create(client)
    _add(client, v["id"], written_by_me=True)
    s = _session(client, v["id"])
    take = _take(client, v["id"], s["id"], _wav(tmp=tmp_path), text="ສະບາຍດີ").json()
    _take(client, v["id"], s["id"], _wav(tmp=tmp_path), text="ສະບາຍດີ")
    client.patch(f"/api/voices/{v['id']}/takes/{take['id']}", json={"review_status": "accepted"})
    detail = client.get(f"/api/voices/{v['id']}/scripts/everyday").json()
    assert [(r["text"], r["takes"], r["accepted"]) for r in detail["sentences"]] == [
        ("ສະບາຍດີ", 2, 1),
        ("ຂອບໃຈຫຼາຍໆ", 0, 0),
        ("ນ້ຳ ແມ່ນ ບໍ່?", 0, 0),
    ]
    assert client.get(f"/api/voices/{v['id']}/scripts/nope").status_code == 404


def test_a_title_in_any_language_gets_a_safe_generated_file_name(client):
    v = _create(client)
    url = f"/api/voices/{v['id']}/scripts"
    params = {"language": "lo", "title": "ຊື່ຂອງຂ້ອຍ", "written_by_me": True}
    items = client.post(url, params=params, content="ສະບາຍດີ\n".encode()).json()["items"]
    again = client.post(url, params=params, content="ຂອບໃຈ\n".encode()).json()["items"]
    assert items[0]["title"] == "ຊື່ຂອງຂ້ອຍ" and items[0]["name"].startswith("list-")
    assert len({s["name"] for s in again}) == 2
    assert all(p.name.isascii() for p in (Path(v["folder"]) / "scripts").iterdir())
