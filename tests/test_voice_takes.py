"""Voice Studio V3: recording sessions and takes (quality checks, originals never overwritten)."""

import io
import json
import math
import wave
from pathlib import Path

from test_voices import OWN, _create

from app.voice.wavinfo import write_wav16

RATE = 16000
APPLIED_OFF = {"echoCancellation": False, "noiseSuppression": False, "autoGainControl": False}
REQUESTED = {**APPLIED_OFF, "channelCount": 1}


def _wav(seconds: float = 2.0, amp: float = 0.3, tmp: Path | None = None) -> bytes:
    quiet = [0.0005 * (1 if i % 2 else -1) for i in range(int(0.4 * RATE))]
    tone = [amp * math.sin(2 * math.pi * 220 * i / RATE) for i in range(int(seconds * RATE))]
    path = (tmp or Path(".")) / "take.wav"
    write_wav16(path, quiet + tone + quiet, RATE)
    data = path.read_bytes()
    path.unlink()
    return data


def _session(client, vid, **over):
    body = {
        "device_label": "USB Mic",
        "sample_rate": 48000,
        "channels": 1,
        "requested": REQUESTED,
        "applied": APPLIED_OFF,
    }
    r = client.post(f"/api/voices/{vid}/sessions", json={**body, **over})
    assert r.status_code == 200, r.text
    return r.json()


def _take(client, vid, sid, data, text="ສະບາຍດີ", lang="lo"):
    return client.post(
        f"/api/voices/{vid}/takes", params={"session_id": sid, "language": lang, "text": text}, content=data
    )


def test_session_records_requested_and_applied_settings_and_warns_on_differences(client):
    v = _create(client)
    first = _session(client, v["id"], room_note="bedroom", distance_note="20 cm")
    assert first["differences"] == [] and first["applied"] == APPLIED_OFF and first["requested"]["channelCount"] == 1
    assert first["app_version"]
    same = _session(client, v["id"])
    assert same["differences"] == []
    other = _session(client, v["id"], device_label="Laptop mic", applied={**APPLIED_OFF, "autoGainControl": True})
    fields = {d["field"] for d in other["differences"]}
    assert fields == {"device_label", "autoGainControl"}
    assert len(client.get(f"/api/voices/{v['id']}/sessions").json()["items"]) == 3


def test_no_session_or_take_without_consent(client):
    v = _create(client, {**OWN, "consent": {"kind": "other", "speaker_name": "Noy", "date": "2026-10-10"}})
    r = client.post(f"/api/voices/{v['id']}/sessions", json={"sample_rate": 48000, "channels": 1})
    assert r.status_code == 409 and r.json()["error"]["code"] == "VOICE_CONSENT_MISSING"


def test_a_take_is_checked_stored_once_and_listed(client, tmp_path):
    v = _create(client)
    s = _session(client, v["id"])
    take = _take(client, v["id"], s["id"], _wav(tmp=tmp_path)).json()
    assert take["review_status"] == "unreviewed" and take["sample_rate"] == RATE and 2700 < take["duration_ms"] < 2900
    assert take["quality"]["warnings"] == [] and take["quality"]["noise_floor_dbfs"] < -50
    path = Path(v["folder"]) / take["audio_path"]
    assert path.parent.name == "recordings" and path.is_file()
    audio = client.get(f"/api/voices/{v['id']}/takes/{take['id']}/audio")
    assert audio.headers["content-type"] == "audio/wav" and audio.content == path.read_bytes()
    loud = _take(client, v["id"], s["id"], _wav(amp=1.0, tmp=tmp_path)).json()
    assert "CLIPPED" in loud["quality"]["warnings"]  # flagged, not refused: a person decides
    short = _take(client, v["id"], s["id"], _wav(seconds=0.1, tmp=tmp_path)).json()
    assert "TOO_SHORT" in short["quality"]["warnings"]
    voices = client.get("/api/voices").json()["items"]
    assert voices[0]["status"] == "recording" and voices[0]["takes"]["unreviewed"] == 3
    stats = client.get(f"/api/voices/{v['id']}/sessions").json()["items"][0]
    assert stats["takes"] == 3 and stats["speech_dbfs_mean"] is not None


def test_compressed_stereo_or_bad_input_is_refused(client, tmp_path):
    v = _create(client)
    s = _session(client, v["id"])
    assert _take(client, v["id"], s["id"], b"\x1aE\xdf\xa3webm").json()["error"]["params"]["reason"] == "NOT_WAV"
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(b"\0\0" * 2 * RATE)
    assert _take(client, v["id"], s["id"], buf.getvalue()).json()["error"]["params"]["reason"] == "not_pcm_mono"
    assert (
        _take(client, v["id"], s["id"], _wav(tmp=tmp_path), lang="fr").json()["error"]["code"] == "VOICE_TAKE_REJECTED"
    )
    assert (
        _take(client, v["id"], s["id"], _wav(tmp=tmp_path), text="  ").json()["error"]["code"] == "VOICE_TAKE_REJECTED"
    )
    assert not list((Path(v["folder"]) / "recordings").iterdir())  # nothing left behind


def test_review_transcript_and_trim_never_change_the_original(client, tmp_path):
    v = _create(client)
    s = _session(client, v["id"])
    take = _take(client, v["id"], s["id"], _wav(tmp=tmp_path)).json()
    path = Path(v["folder"]) / take["audio_path"]
    before = path.read_bytes()
    url = f"/api/voices/{v['id']}/takes/{take['id']}"
    r = client.patch(
        url, json={"review_status": "accepted", "text": "ສະບາຍດີ ທຸກຄົນ", "trim_start_ms": 300, "trim_end_ms": 2500}
    )
    body = r.json()
    assert body["review_status"] == "accepted" and body["text"] == "ສະບາຍດີ ທຸກຄົນ"
    assert body["quality"]["trim"] == {"start_ms": 300, "end_ms": 2500}
    assert path.read_bytes() == before
    assert (
        client.patch(url, json={"trim_start_ms": 2600, "trim_end_ms": 100}).json()["error"]["code"]
        == "VOICE_TRIM_INVALID"
    )
    manifest = json.loads((Path(v["folder"]) / "voice.json").read_text(encoding="utf-8"))
    assert manifest["takes"]["accepted"] == 1


def test_deleting_a_take_keeps_its_session(client, tmp_path):
    v = _create(client)
    s = _session(client, v["id"])
    take = _take(client, v["id"], s["id"], _wav(tmp=tmp_path)).json()
    assert client.delete(f"/api/voices/{v['id']}/takes/{take['id']}").json() == {"deleted": take["id"]}
    assert not (Path(v["folder"]) / take["audio_path"]).exists()
    assert len(client.get(f"/api/voices/{v['id']}/sessions").json()["items"]) == 1
    other = _create(client)
    assert client.get(f"/api/voices/{other['id']}/takes/{take['id']}/audio").status_code == 404


def test_an_accepted_take_goes_to_the_lab_once(client, cfg, tmp_path):
    v = _create(client)
    s = _session(client, v["id"])
    take = _take(client, v["id"], s["id"], _wav(tmp=tmp_path)).json()
    url = f"/api/voices/{v['id']}/takes/{take['id']}/to-lab"
    assert client.post(url, json={"name": "ref_short"}).json()["error"]["code"] == "VOICE_TAKE_NOT_ACCEPTED"
    client.patch(f"/api/voices/{v['id']}/takes/{take['id']}", json={"review_status": "accepted"})
    out = client.post(url, json={"name": "ref_short"}).json()
    refs = cfg.data_dir / "voice-lab" / "refs"
    assert (
        Path(out["wav"]) == refs / "ref_short.wav"
        and (refs / "ref_short.txt").read_text(encoding="utf-8") == "ສະບາຍດີ\n"
    )
    assert client.post(url, json={"name": "ref_short"}).status_code == 409
    assert client.post(url, json={"name": "../x"}).status_code == 422


def test_speech_recognition_is_a_hint_that_never_changes_the_take(client, tmp_path):
    class FakeWhisper:
        def __init__(self):
            self.calls = []

        def transcribe(self, path, language):
            self.calls.append((Path(path).name, language))
            return {"text": "ສະບາຍດີ ທຸກ", "language": "lo", "device": "cpu"}

    fake = FakeWhisper()
    client.app.state.whisper = fake
    v = _create(client)
    s = _session(client, v["id"])
    take = _take(client, v["id"], s["id"], _wav(tmp=tmp_path)).json()
    client.patch(f"/api/voices/{v['id']}/takes/{take['id']}", json={"review_status": "rejected"})
    out = client.post(f"/api/voices/{v['id']}/takes/{take['id']}/asr-hint").json()
    hint = out["quality"]["asr_hint"]
    assert (
        hint["text"] == "ສະບາຍດີ ທຸກ" and hint["language_setting"] == "lo" and hint["model"] and hint["device"] == "cpu"
    )
    assert out["text"] == "ສະບາຍດີ" and out["review_status"] == "rejected"  # unchanged
    assert fake.calls == [(f"{take['id']}.wav", "lo")]
    client.patch("/api/settings", json={"voices.asr_hint.lo": False})
    off = client.post(f"/api/voices/{v['id']}/takes/{take['id']}/asr-hint")
    assert off.status_code == 409 and off.json()["error"]["code"] == "VOICE_HINT_OFF"
