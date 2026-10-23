"""Phase 17 item 137: CER of a speech model on Voice Studio's accepted takes."""

import time

from app.services import cer as service


def test_cer_counts_characters_after_one_lao_spelling_and_without_spaces():
    assert service.cer("ສະບາຍດີ", "ສະບາຍ ດີ")[0] == 0.0  # spaces are not errors (Lao has none)
    assert service.cer("ຫຼາຍ", "ຫລາຍ")[0] == 0.0  # the same word in two spellings
    assert service.cer("Hello, world!", "hello world")[0] == 0.0
    rate, n, chars = service.cer("ສະບາຍດີ", "ສະບາຍ")
    assert (n, chars) == (2, 7) and round(rate, 3) == 0.286
    assert service.cer("", "anything") == (0.0, 0, 0)
    assert service.edits("kitten", "sitting") == 3


class FakeWhisper:
    def __init__(self, heard):
        self.calls, self.heard = [], heard

    def transcribe(self, path, language, size=None):
        self.calls.append(size)
        return {"text": next((t for k, t in self.heard.items() if k in path), ""), "device": "cpu"}


def _voice_with_takes(client, tmp_path):
    from test_voice_takes import _session, _take, _wav

    from tests.test_voices import _create

    v = _create(client)
    sid = _session(client, v["id"])["id"]
    ids = []
    for text, status in (("ສະບາຍດີ", "accepted"), ("ຂອບໃຈ", "accepted"), ("ບໍ່ນັບ", "rejected")):
        take = _take(client, v["id"], sid, _wav(tmp=tmp_path), text=text).json()
        client.patch(f"/api/voices/{v['id']}/takes/{take['id']}", json={"review_status": status})
        ids.append(take["id"])
    return v["id"], ids


def test_a_test_transcribes_accepted_takes_with_the_chosen_model(client, cfg, monkeypatch, tmp_path):
    from app.voice import models

    vid, ids = _voice_with_takes(client, tmp_path)
    fake = FakeWhisper(heard={ids[0]: "ສະບາຍ ດີ"})
    monkeypatch.setattr(client.app.state.cer, "_whisper", fake)
    r = client.post(f"/api/voices/{vid}/cer", json={"model": "lao-buzzasr"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "VOICE_MODEL_MISSING"
    path = models.model_dir(cfg.data_dir / "models", "whisper", "lao-buzzasr")
    path.mkdir(parents=True)
    (path / models.MARKER).write_text("ok")
    run = client.post(f"/api/voices/{vid}/cer", json={"model": "lao-buzzasr"}).json()
    assert run["takes"] == 2 and run["status"] == "running"
    for _ in range(100):
        listed = client.get(f"/api/voices/{vid}/cer").json()
        if listed["runs"][0]["status"] != "running":
            break
        time.sleep(0.05)
    done = listed["runs"][0]
    assert done["status"] == "done" and fake.calls == ["lao-buzzasr", "lao-buzzasr"]
    # take a: all 7 characters right; take b: nothing heard, 5 of 5 wrong -> 5 / 12 over all characters
    assert done["cer"] == round(5 / 12, 4) and [x["cer"] for x in done["results"]] == [0.0, 1.0]
    assert listed["takes"] == 2 and listed["progress"] is None
    assert client.delete(f"/api/voices/cer/{done['id']}").json() == {"deleted": done["id"]}
    assert client.post(f"/api/voices/{vid}/cer", json={"model": "huge"}).status_code == 400
