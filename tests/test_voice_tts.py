"""Lao text-to-speech: chunking (no spaces between words), WAV output, errors."""

import io
import wave

import pytest

from app.errors import AppError
from app.voice import models
from app.voice.tts import CHUNK_CHARS, LaoTTS, chunk_text, to_wav

LAO = "ສະບາຍດີ"  # 7 characters, no spaces


def test_chunks_respect_limit_without_spaces():
    text = LAO * 100  # 700 characters, no spaces at all
    chunks = chunk_text(text)
    assert all(len(c) <= CHUNK_CHARS for c in chunks)
    assert "".join(chunks) == text


def test_chunks_prefer_spaces_and_punctuation():
    text = ("ສະບາຍດີ ທ່ານ. " * 30).strip()
    chunks = chunk_text(text, limit=50)
    assert all(len(c) <= 50 for c in chunks)
    assert all(not c.startswith(" ") and not c.endswith(" ") for c in chunks)
    assert " ".join(chunks).replace("  ", " ") == text
    assert chunk_text("   ") == []


def test_wav_header_and_length():
    data = to_wav([0.0, 0.5, -1.0, 2.0], 16000)
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 16000, 4)


def ready(tmp_path):
    path = models.model_dir(tmp_path, "tts")
    path.mkdir(parents=True)
    (path / models.MARKER).write_text("ok")


def test_speak_joins_chunks_into_one_wav(tmp_path):
    ready(tmp_path)
    seen = []

    def loader(path):
        def synth(text, speed=1.0):
            seen.append(text)
            return [0.1] * 100

        return synth, 16000

    tts = LaoTTS(tmp_path, loader=loader)
    wav = tts.speak(LAO * 60)  # 420 characters -> 3 chunks
    assert len(seen) == 3
    with wave.open(io.BytesIO(wav)) as w:
        assert w.getnframes() == 3 * 100 + 2 * int(16000 * 0.15)
    assert tts.status()["loaded"] is True


def test_errors(tmp_path):
    with pytest.raises(AppError) as e:
        LaoTTS(tmp_path, loader=lambda p: (lambda t, s=1.0: [], 16000)).speak(LAO)
    assert e.value.code == "VOICE_MODEL_MISSING"

    ready(tmp_path)

    def needs_uroman(path):
        raise AppError("TTS_UROMAN_REQUIRED", 501, command="pip install uroman")

    with pytest.raises(AppError) as e:
        LaoTTS(tmp_path, loader=needs_uroman).speak(LAO)
    assert e.value.code == "TTS_UROMAN_REQUIRED"

    def broken(path):
        def synth(text, speed=1.0):
            raise RuntimeError("bad input")

        return synth, 16000

    with pytest.raises(AppError) as e:
        LaoTTS(tmp_path, loader=broken).speak(LAO)
    assert e.value.code == "TTS_FAILED"

    with pytest.raises(AppError) as e:
        LaoTTS(tmp_path, loader=broken).speak("   ")
    assert e.value.code == "TTS_EMPTY"


def test_tts_route_returns_wav(client):
    class Fake:
        def speak(self, text, speed=1.0):
            return to_wav([0.0] * 10, 16000)

        def status(self):
            return {}

    client.app.state.tts = Fake()
    r = client.post("/api/voice/tts", json={"text": LAO})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"


def test_lao_letters_the_model_lacks_are_split_into_ones_it_has():
    from app.voice.tts import prepare_text

    # ຳ ໜ ໝ are not in MMS-TTS Lao's vocabulary (it dropped them silently); NFKC splits them
    assert prepare_text("ຈຳ ໜຶ່ງ ໝາ") == "ຈໍາ ຫນຶ່ງ ຫມາ"
    assert prepare_text("  ແມວ \n ໂຕ  ") == "ແມວ ໂຕ"


def test_speak_gets_the_split_letters(tmp_path):
    from app.voice import tts

    seen: list[str] = []

    def loader(path):
        return (lambda text, speed=1.0: seen.append(text) or [0.0] * 10), 16000

    (tmp_path / "tts").mkdir()
    engine = tts.LaoTTS(tmp_path, loader=loader)
    engine._synth, engine._rate = loader(None)
    engine.speak("ແບບຈຳລອງ")
    assert seen == ["ແບບຈໍາລອງ"]


def test_speed_setting_reaches_the_lao_voice(client):
    from app.voice.tts import to_wav

    got = []

    class Fake:
        def speak(self, text, speed=1.0):
            got.append(speed)
            return to_wav([0.0] * 10, 16000)

    client.app.state.tts = Fake()
    assert client.patch("/api/settings", json={"voice.speed": 1.3}).status_code == 200
    assert client.post("/api/voice/tts", json={"text": "ສະບາຍດີ", "lang": "lo"}).status_code == 200
    assert got == [1.3]
    # whole numbers are the same speed; other values are refused
    assert client.patch("/api/settings", json={"voice.speed": 1}).json()["values"]["voice.speed"] == 1.0
    assert client.patch("/api/settings", json={"voice.speed": 2}).json()["error"]["code"] == "INVALID_SETTING"


def test_why_a_chosen_voice_was_not_used_is_told_in_one_word():
    from app.errors import AppError
    from app.routers.voice import fallback_kind

    def failed(reason):
        return AppError("VOICE_ENGINE_FAILED", 500, engine="omnivoice", reason=reason)

    assert fallback_kind(failed("OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")) == "vram"
    assert fallback_kind(failed("timeout")) == "timeout"
    assert fallback_kind(failed("RuntimeError: bad")) == "engine"
    assert fallback_kind(AppError("VOICE_NOT_READY", 409, voice_id="v", voice_status="draft")) == "not_ready"
    assert fallback_kind(AppError("SOMETHING_ELSE")) == "other"
