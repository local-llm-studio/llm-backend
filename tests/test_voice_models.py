"""Voice Studio V5-V7: reference voice models, the blind listening session, reading with a voice."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from test_voice_takes import _session, _take, _wav
from test_voices import _create

from app.voice import engines as engines_mod
from app.voice.wavinfo import read_wav, write_wav16

RATE = 24000


class FakeWorker:
    def __init__(self):
        self.calls = []

    def speak(self, text, ref, ref_text, language, out, speed=1.0):
        self.calls.append((text, Path(ref).name, ref_text, language))
        tone = [0.2 * math.sin(2 * math.pi * 300 * i / RATE) for i in range(int(0.3 * RATE))]
        write_wav16(Path(out), tone, RATE)
        return {"ok": True, "seconds": 0.1}


class FakeEngines:
    def __init__(self):
        self.worker = FakeWorker()

    def get(self, name):
        return self.worker

    def status(self):
        return {"omnivoice": {"installed": True}}

    def unload_if_idle(self, s):
        return False

    def shutdown(self):
        pass


class FakeTTS:
    def speak(self, text, speed=1.0):
        buf = Path(__file__).parent / "_mms.wav"
        write_wav16(buf, [0.1] * 1600, 16000)
        data = buf.read_bytes()
        buf.unlink()
        return data


@pytest.fixture
def voice_setup(client, tmp_path):
    client.app.state.voice_engines = FakeEngines()
    client.app.state.tts = FakeTTS()
    v = _create(client)
    s = _session(client, v["id"])
    take = _take(client, v["id"], s["id"], _wav(tmp=tmp_path), text="ສະບາຍດີ ຂ້ອຍຊື່ຕ້ອມ").json()
    client.patch(f"/api/voices/{v['id']}/takes/{take['id']}", json={"review_status": "accepted"})
    script = "ສະບາຍດີ ຂ້ອຍຊື່ຕ້ອມ\nຂອບໃຈຫຼາຍໆ\nມື້ນີ້ອາກາດດີ\nໄປກິນເຂົ້າ\n"
    client.post(
        f"/api/voices/{v['id']}/scripts",
        params={"name": "test", "language": "lo", "written_by_me": True},
        content=script.encode(),
    )
    return v, take


def _model(client, v, take):
    r = client.post(f"/api/voices/{v['id']}/models", json={"engine": "omnivoice", "take_id": take["id"]})
    assert r.status_code == 200, r.text
    return r.json()


def test_a_reference_model_copies_the_accepted_take_with_a_manifest(client, voice_setup):
    v, take = voice_setup
    m = _model(client, v, take)
    folder = Path(v["folder"]) / "models" / m["id"]
    assert (folder / "reference.wav").read_bytes() == (Path(v["folder"]) / take["audio_path"]).read_bytes()
    assert (folder / "reference.txt").read_text(encoding="utf-8").strip() == "ສະບາຍດີ ຂ້ອຍຊື່ຕ້ອມ"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sha256"] == m["sha256"] and manifest["engine"] == "omnivoice" and "CC-BY-NC" in m["license_note"]
    assert m["measured"]["warnings"] == ["REF_TOO_SHORT"]  # 2.8 s: OmniVoice's README asks for 3-10 s (flagged)
    unaccepted = _take(client, v["id"], _session(client, v["id"])["id"], _wav(tmp=folder.parent)).json()
    r = client.post(f"/api/voices/{v['id']}/models", json={"engine": "omnivoice", "take_id": unaccepted["id"]})
    assert r.json()["error"]["code"] == "VOICE_TAKE_NOT_ACCEPTED"
    assert (
        client.post(f"/api/voices/{v['id']}/models", json={"engine": "xtts", "take_id": take["id"]}).status_code == 422
    )


def test_trying_a_voice_uses_the_reference_and_caches_per_voice(client, voice_setup):
    v, take = voice_setup
    m = _model(client, v, take)
    url = f"/api/voices/{v['id']}/models/{m['id']}/try"
    first = client.post(url, json={"text": "ສະບາຍດີ"})
    assert first.status_code == 200 and first.headers["x-voice-cached"] == "false"
    assert read_wav_bytes(first.content).rate == RATE
    second = client.post(url, json={"text": "ສະບາຍດີ"})
    assert second.headers["x-voice-cached"] == "true" and second.content == first.content
    worker = client.app.state.voice_engines.worker
    assert worker.calls == [("ສະບາຍດີ", "reference.wav", "ສະບາຍດີ ຂ້ອຍຊື່ຕ້ອມ", "lo")]
    # another model of the same voice never gets this cache entry
    m2 = _model(client, v, take)
    client.post(f"/api/voices/{v['id']}/models/{m2['id']}/try", json={"text": "ສະບາຍດີ"})
    assert len(worker.calls) == 2


def read_wav_bytes(data: bytes):
    p = Path(__file__).parent / "_tmp_read.wav"
    p.write_bytes(data)
    try:
        return read_wav(p)
    finally:
        p.unlink()


def test_a_changed_reference_clip_is_refused(client, voice_setup):
    v, take = voice_setup
    m = _model(client, v, take)
    (Path(v["folder"]) / m["artifact_path"]).write_bytes(b"RIFF....tampered")
    r = client.post(f"/api/voices/{v['id']}/models/{m['id']}/try", json={"text": "x"})
    assert r.json()["error"]["code"] == "VOICE_MODEL_INVALID"


def test_blind_session_hides_labels_until_finished_then_approval_makes_the_voice_ready(client, voice_setup):
    v, take = voice_setup
    m = _model(client, v, take)
    base = f"/api/voices/{v['id']}/evals"
    ev = client.post(base, json={"model_id": m["id"], "script": "test", "count": 10, "seed": 7}).json()
    texts = {i["text"] for i in ev["items"]}
    assert "ສະບາຍດີ ຂ້ອຍຊື່ຕ້ອມ" not in texts  # the reference sentence is held out
    assert len(ev["items"]) == 6 and all("label" not in i for i in ev["items"])  # 3 sentences x (voice, current)
    again = client.post(base, json={"model_id": m["id"], "script": "test", "count": 10, "seed": 7}).json()
    assert [i["text"] for i in again["items"]] == [i["text"] for i in ev["items"]]  # reproducible order
    audio = client.get(f"{base}/{ev['id']}/items/A001/audio")
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    assert client.post(f"{base}/{ev['id']}/finish").json()["error"]["code"] == "VOICE_EVAL_NO_RATINGS"
    ratings = [
        {"item": i["item"], "intelligibility": 4, "naturalness": 3, "similarity": 4, "pronunciation": 4}
        for i in ev["items"]
    ]
    assert client.post(f"{base}/{ev['id']}/ratings", json={"rater": "Noy", "ratings": ratings}).status_code == 200
    bad = [{"item": "A999", "intelligibility": 4}]
    assert (
        client.post(f"{base}/{ev['id']}/ratings", json={"rater": "Noy", "ratings": bad}).json()["error"]["code"]
        == "VOICE_EVAL_INVALID"
    )
    assert (
        client.post(f"{base}/{ev['id']}/decide", json={"approve": True}).json()["error"]["code"]
        == "VOICE_EVAL_NOT_FINISHED"
    )
    done = client.post(f"{base}/{ev['id']}/finish").json()
    assert done["status"] == "finished" and all("label" in i for i in done["items"])
    assert done["summary"]["engines"]["voice"]["items_rated"] == 3 and "prove little" in done["summary"]["note"]
    assert (
        client.post(f"{base}/{ev['id']}/ratings", json={"rater": "Kham", "ratings": ratings}).json()["error"]["code"]
        == "VOICE_EVAL_CLOSED"
    )
    client.post(f"{base}/{ev['id']}/decide", json={"approve": True})
    assert client.get("/api/voices").json()["items"][0]["status"] == "ready"
    models = client.get(f"/api/voices/{v['id']}/models").json()["items"]
    assert models[0]["approved"] is True


def test_the_app_reads_only_with_a_ready_approved_voice_and_falls_back(client, voice_setup):
    v, take = voice_setup
    m = _model(client, v, take)
    client.patch("/api/settings", json={"voice.speaker.lo": m["id"]})
    assert client.get("/api/voices/speakers").json()["items"] == []  # not ready yet
    # not approved yet: the current Lao voice answers, and says why
    r = client.post("/api/voice/tts", json={"text": "ສະບາຍດີ", "lang": "lo"})
    assert (
        r.status_code == 200
        and r.headers["x-voice"] == "default"
        and r.headers["x-voice-fallback"] == "VOICE_NOT_READY"
    )
    # Thai without a usable voice: the browser speaks (no audio from here)
    client.patch("/api/settings", json={"voice.speaker.th": m["id"]})
    assert client.post("/api/voice/tts", json={"text": "สวัสดี", "lang": "th"}).json()["error"]["code"] == "TTS_NO_VOICE"
    # approve through a finished session
    base = f"/api/voices/{v['id']}/evals"
    ev = client.post(base, json={"model_id": m["id"], "script": "test", "count": 2, "seed": 1}).json()
    client.post(
        f"{base}/{ev['id']}/ratings",
        json={"rater": "Tom", "ratings": [{"item": ev["items"][0]["item"], "naturalness": 4}]},
    )
    client.post(f"{base}/{ev['id']}/finish")
    client.post(f"{base}/{ev['id']}/decide", json={"approve": True})
    r = client.post("/api/voice/tts", json={"text": "ສະບາຍດີ", "lang": "lo"})
    assert r.headers["x-voice"] == m["id"]
    assert client.get("/api/voices/speakers").json()["items"] == [
        {"model_id": m["id"], "voice_id": v["id"], "voice_name": v["name"], "engine": "omnivoice", "language": "lo"}
    ]

    # the engine fails: the current voice instead
    class Broken(FakeWorker):
        def speak(self, *a):
            from app.errors import AppError

            raise AppError("VOICE_ENGINE_FAILED", 500, engine="omnivoice", reason="x")

    client.app.state.voice_engines.worker = Broken()
    r = client.post("/api/voice/tts", json={"text": "ຂໍ້ຄວາມໃໝ່", "lang": "lo"})
    assert r.headers["x-voice"] == "default" and r.headers["x-voice-fallback"] == "VOICE_ENGINE_FAILED"


def test_no_audio_for_a_voice_without_consent(client, voice_setup, tmp_path):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import Voice

    v, take = voice_setup
    m = _model(client, v, take)
    with Session(get_engine()) as s:
        row = s.get(Voice, v["id"])
        row.consent_json = "{}"
        s.add(row)
        s.commit()
    r = client.post(f"/api/voices/{v['id']}/models/{m['id']}/try", json={"text": "ສະບາຍດີ"})
    assert r.json()["error"]["code"] == "VOICE_CONSENT_MISSING"
    assert client.app.state.voice_engines.worker.calls == []


def test_speaker_setting_takes_only_a_model_id(client):
    assert client.patch("/api/settings", json={"voice.speaker.lo": "../x"}).json()["error"]["code"] == "INVALID_SETTING"
    assert client.patch("/api/settings", json={"voice.speaker.lo": ""}).status_code == 200


def test_engine_worker_protocol_with_a_fake_process(tmp_path):
    """The real worker class against a small stand-in process: ready line, library noise, answer."""
    lab = tmp_path / "voice-lab"
    spec = engines_mod.ENGINES["omnivoice"]
    py = lab / "envs" / spec.venv / "Scripts" / "python.exe"
    py.parent.mkdir(parents=True)
    py.write_bytes(b"")
    (lab / "models" / spec.model).mkdir(parents=True)
    for f in spec.files:
        (lab / "models" / spec.model / f).parent.mkdir(parents=True, exist_ok=True)
        (lab / "models" / spec.model / f).write_bytes(b"x")
    fake = (
        "import json,sys\n"
        "print('some library banner')\n"
        "print(json.dumps({'ready': True}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    r = json.loads(line)\n"
        "    open(r['out'], 'wb').write(b'RIFF')\n"
        "    print(json.dumps({'id': r['id'], 'ok': True, 'seconds': 0.5}), flush=True)\n"
    )

    def popen(cmd, **kw):
        assert cmd[1:4] == ["-m", "voice_lab.worker", "--engine"] and "omnivoice" in cmd
        kw.pop("creationflags", None)
        return subprocess.Popen([sys.executable, "-c", fake], **kw)

    worker = engines_mod.EngineWorker(tmp_path, spec, popen=popen)
    out = tmp_path / "o.wav"
    answer = worker.speak("ສະບາຍດີ", tmp_path / "ref.wav", "x", "lo", out)
    assert answer["ok"] and out.read_bytes() == b"RIFF" and worker.load_seconds is not None
    import time

    assert worker.unload_if_idle(0.0) is False  # 0 = never
    time.sleep(0.05)  # Windows' clock ticks about every 15 ms
    assert worker.unload_if_idle(0.01) is True and worker.proc is None
    worker.stop()


def test_an_engine_that_is_not_installed_is_reported(tmp_path):
    from app.errors import AppError

    status = engines_mod.Engines(tmp_path).status()
    assert status["omnivoice"]["installed"] is False and status["sebridge"]["installed"] is False
    with pytest.raises(AppError) as e:
        engines_mod.Engines(tmp_path).get("omnivoice").speak("x", tmp_path / "r.wav", "", "lo", tmp_path / "o.wav")
    assert e.value.code == "VOICE_ENGINE_UNSUPPORTED"


def test_a_model_still_downloading_is_not_installed(tmp_path):
    spec = engines_mod.ENGINES["omnivoice"]
    lab = tmp_path / "voice-lab"
    py = lab / "envs" / spec.venv / "Scripts" / "python.exe"
    py.parent.mkdir(parents=True)
    py.write_bytes(b"")
    model = lab / "models" / spec.model
    (model / "audio_tokenizer").mkdir(parents=True)
    (model / "config.json").write_text("{}")
    assert engines_mod.installed(tmp_path, spec)["installed"] is False  # weights missing
    for f in spec.files:
        (model / f).write_bytes(b"x")
    partial = model / ".cache" / "huggingface" / "download"
    partial.mkdir(parents=True)
    (partial / "abc.incomplete").write_bytes(b"x")
    assert engines_mod.installed(tmp_path, spec)["installed"] is False  # a download in progress
    (partial / "abc.incomplete").unlink()
    assert engines_mod.installed(tmp_path, spec)["installed"] is True
