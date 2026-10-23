"""Voice Studio: importing a recording made outside the app (a phone), as a take."""

import io
import math
import wave
from pathlib import Path

import pytest
from test_voices import _create

av = pytest.importorskip("av")


def _encoded(container: str, codec: str, rate=44_100, seconds=2.0, layout="stereo") -> bytes:
    """A tone with a little silence around it, encoded like a phone's recorder would."""
    import numpy as np

    n = int(rate * seconds)
    t = np.arange(n) / rate
    tone = np.concatenate([np.zeros(int(0.4 * rate)), 0.3 * np.sin(2 * math.pi * 220 * t), np.zeros(int(0.4 * rate))])
    buf = io.BytesIO()
    with av.open(buf, "w", format=container) as out:
        stream = out.add_stream(codec, rate=rate, layout=layout)
        channels = 2 if layout == "stereo" else 1
        data = np.tile(tone.astype("float32"), (channels, 1)) if codec != "pcm_s16le" else None
        if codec == "pcm_s16le":
            frame = av.AudioFrame.from_ndarray(
                (np.tile(tone, (channels, 1)).T.reshape(1, -1) * 32767).astype("int16"), format="s16", layout=layout
            )
        else:
            frame = av.AudioFrame.from_ndarray(data, format="fltp", layout=layout)
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


@pytest.mark.parametrize(("container", "codec"), [("mp4", "aac"), ("wav", "pcm_s16le")])
def test_a_phone_recording_becomes_a_checked_mono_take(client, container, codec):
    v = _create(client)
    data = _encoded(container, codec)
    r = client.post(f"/api/voices/{v['id']}/takes/import", params={"language": "lo", "text": "ສະບາຍດີ"}, content=data)
    assert r.status_code == 200, r.text
    take = r.json()
    assert take["text"] == "ສະບາຍດີ" and take["review_status"] == "unreviewed" and take["sample_rate"] == 44_100
    with wave.open(str(Path(v["folder"]) / take["audio_path"])) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == 44_100
        assert 2.5 < w.getnframes() / 44_100 < 3.2  # about the 2.8 s that were recorded
    sessions = client.get(f"/api/voices/{v['id']}/sessions").json()["items"]
    assert [s["device_label"] for s in sessions] == ["Imported from files"]


def test_an_unreadable_file_or_no_text_is_refused(client):
    v = _create(client)
    url = f"/api/voices/{v['id']}/takes/import"
    r = client.post(url, params={"language": "lo", "text": "ສະບາຍດີ"}, content=b"not audio at all")
    assert r.json()["error"]["code"] == "VOICE_IMPORT_UNREADABLE"
    r = client.post(url, params={"language": "lo", "text": " "}, content=_encoded("mp4", "aac"))
    assert r.json()["error"]["code"] == "VOICE_TAKE_REJECTED"
