"""Speech recognition service, model downloads and the voice routes (with fakes, no torch needed)."""

import sys
import threading
import time
import types

import pytest

from app.errors import AppError
from app.voice import deps, models
from app.voice.stt import WhisperService

GB = 1024**3


def downloaded(root, size="small"):
    path = models.model_dir(root, "whisper", size)
    path.mkdir(parents=True, exist_ok=True)
    (path / models.MARKER).write_text("ok")
    return path


class FakeModel:
    def __init__(self, device, fail=False, delay=0.0):
        self.device, self.fail, self.delay, self.calls = device, fail, delay, []

    def transcribe(self, path, language=None, vad_filter=False, beam_size=1, initial_prompt=None):
        self.calls.append({"language": language, "vad_filter": vad_filter, "prompt": initial_prompt})

        def segments():
            time.sleep(self.delay)
            if self.fail:
                raise RuntimeError("CUDA error: no kernel image is available")
            yield types.SimpleNamespace(text=" ສະບາຍດີ ")
            yield types.SimpleNamespace(text="ครับ ")

        return segments(), types.SimpleNamespace(language=language or "lo")


class Loader:
    def __init__(self, cuda_load_fails=False, cuda_run_fails=False, delay=0.0):
        self.cuda_load_fails, self.cuda_run_fails, self.delay = cuda_load_fails, cuda_run_fails, delay
        self.loads: list[tuple[str, str]] = []
        self.models: list[FakeModel] = []

    def __call__(self, path, device, compute_type):
        self.loads.append((device, compute_type))
        if device == "cuda" and self.cuda_load_fails:
            raise RuntimeError("Could not load library cudnn_ops64_9.dll")
        m = FakeModel(device, fail=device == "cuda" and self.cuda_run_fails, delay=self.delay)
        self.models.append(m)
        return m


def service(tmp_path, loader, free_vram=8 * GB, size="small"):
    return WhisperService(tmp_path, size=lambda: size, free_vram_bytes=lambda: free_vram, loader=loader)


def test_gpu_first_with_int8_float16_and_explicit_language(tmp_path):
    downloaded(tmp_path)
    loader = Loader()
    svc = service(tmp_path, loader)
    out = svc.transcribe("a.webm", "lo")
    assert out == {"text": "ສະບາຍດີ ครับ", "language": "lo", "device": "cuda"}
    assert loader.loads == [("cuda", "int8_float16")]
    assert loader.models[0].calls[0]["language"] == "lo" and loader.models[0].calls[0]["vad_filter"] is True
    assert "ພາສາລາວ" in loader.models[0].calls[0]["prompt"]  # Lao script prompt keeps Lao letters
    svc.transcribe("a.webm", "auto")
    assert loader.models[0].calls[-1]["language"] is None  # only "auto" lets Whisper detect
    assert loader.models[0].calls[-1]["prompt"] is None
    svc.transcribe("a.webm", "th")
    assert loader.models[0].calls[-1]["prompt"] is None


def test_falls_back_to_cpu_when_gpu_fails_to_load(tmp_path):
    downloaded(tmp_path)
    loader = Loader(cuda_load_fails=True)
    svc = service(tmp_path, loader)
    assert svc.transcribe("a.webm", "th")["device"] == "cpu"
    assert loader.loads == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert svc.status()["fallback_reason"] == "CUDA_FAILED"
    svc.unload()
    svc.transcribe("a.webm", "th")
    assert loader.loads[-1] == ("cpu", "int8")  # does not retry a GPU that already failed


def test_falls_back_to_cpu_when_gpu_fails_while_running(tmp_path):
    downloaded(tmp_path)
    loader = Loader(cuda_run_fails=True)
    out = service(tmp_path, loader).transcribe("a.webm", "en")
    assert out["device"] == "cpu" and out["text"]
    assert loader.loads == [("cuda", "int8_float16"), ("cpu", "int8")]


def test_cpu_when_no_gpu_or_not_enough_vram(tmp_path):
    downloaded(tmp_path)
    no_gpu = service(tmp_path, Loader(), free_vram=None)
    assert no_gpu.transcribe("a.webm", "lo")["device"] == "cpu"
    assert no_gpu.status()["fallback_reason"] == "NO_NVIDIA_GPU"
    low = service(tmp_path, Loader(), free_vram=200 * 1024**2)
    assert low.transcribe("a.webm", "lo")["device"] == "cpu"
    assert low.status()["fallback_reason"] == "VRAM_LOW"


def test_model_must_be_downloaded_first(tmp_path):
    with pytest.raises(AppError) as e:
        service(tmp_path, Loader()).transcribe("a.webm", "lo")
    assert e.value.code == "VOICE_MODEL_MISSING" and e.value.params == {"kind": "whisper", "size": "small"}


def test_requests_are_serialised(tmp_path):
    downloaded(tmp_path)
    loader = Loader(delay=0.05)
    svc = service(tmp_path, loader)
    active, peak = [0], [0]
    original = FakeModel.transcribe

    def counting(self, *a, **k):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        try:
            segs, info = original(self, *a, **k)
            return list(segs), info
        finally:
            active[0] -= 1

    FakeModel.transcribe = counting
    try:
        threads = [threading.Thread(target=svc.transcribe, args=("a.webm", "lo")) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        FakeModel.transcribe = original
    assert peak[0] == 1 and len(loader.loads) == 1


def test_idle_unload(tmp_path):
    downloaded(tmp_path)
    svc = service(tmp_path, Loader())
    svc.transcribe("a.webm", "lo")
    assert svc.unload_if_idle(3600) is False
    svc.last_used -= 7200
    assert svc.unload_if_idle(3600) is True and svc.status()["loaded"] is False
    assert svc.unload_if_idle(0) is False  # 0 = never unload


def test_extra_missing(monkeypatch):
    monkeypatch.setattr(deps.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(AppError) as e:
        deps.require("faster_whisper")
    assert e.value.code == "VOICE_EXTRA_MISSING" and e.value.params["command"] == deps.INSTALL_COMMAND


# --- downloads --------------------------------------------------------------------------


def test_download_refuses_when_disk_is_too_small(tmp_path, monkeypatch):
    dl = models.Downloads(tmp_path)
    monkeypatch.setattr(dl, "repo_size", lambda repo: 3 * GB)
    monkeypatch.setattr(models.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=2 * GB))
    monkeypatch.setattr(deps, "require", lambda *m: None)
    with pytest.raises(AppError) as e:
        dl.start("whisper", "large-v3")
    assert e.value.code == "DISK_SPACE_LOW" and e.value.params["needed"] == 3 * GB


def test_download_marks_complete(tmp_path, monkeypatch):

    def fake_fetch(job, repo, pinned):  # the download runs in its own process in the app
        (job.path / "model.bin").write_bytes(b"x" * 10)

    monkeypatch.setattr(deps, "require", lambda *m: None)
    dl = models.Downloads(tmp_path, fetch=fake_fetch)
    monkeypatch.setattr(dl, "repo_size", lambda repo: 10)
    job = dl.start("whisper", "small")
    for _ in range(100):
        if job.state != "running":
            break
        time.sleep(0.01)
    assert job.state == "done"
    assert models.is_downloaded(models.model_dir(tmp_path, "whisper", "small"))
    assert dl.status("whisper", "small")["state"] == "done"
    with pytest.raises(AppError):  # tiny and base are no longer offered
        models.repo_for("whisper", "tiny")


# --- routes -----------------------------------------------------------------------------


def test_transcribe_route(client, tmp_path):
    calls = []

    class FakeService:
        def transcribe(self, path, lang):
            calls.append(lang)
            return {"text": "ສະບາຍດີ", "language": lang, "device": "cpu"}

    client.app.state.whisper = FakeService()
    r = client.post("/api/voice/transcribe?lang=lo", content=b"\x1aE\xdf\xa3 fake webm")
    assert r.json() == {"text": "ສະບາຍດີ", "language": "lo", "device": "cpu"} and calls == ["lo"]
    assert client.post("/api/voice/transcribe", content=b"").json()["error"]["code"] == "AUDIO_EMPTY"


def test_voice_status_without_models(client):
    data = client.get("/api/voice/status").json()
    assert data["whisper"]["loaded"] is False and data["whisper"]["downloaded"] is False
    assert data["downloads"]["whisper"]["state"] == "missing"


def test_voice_settings_validation(client):
    assert client.patch("/api/settings", json={"voice.whisper_model": "small"}).status_code == 200
    assert (
        client.patch("/api/settings", json={"voice.whisper_model": "huge"}).json()["error"]["code"] == "INVALID_SETTING"
    )
    assert (
        client.patch("/api/settings", json={"voice.idle_unload_minutes": False}).json()["error"]["code"]
        == "INVALID_SETTING"
    )
    assert client.patch("/api/settings", json={"voice.idle_unload_minutes": 0}).status_code == 200
    assert client.patch("/api/settings", json={"voice.language": "lo"}).status_code == 200


def test_idle_check_never_waits_for_a_running_transcription(tmp_path):
    downloaded(tmp_path)
    svc = service(tmp_path, Loader())
    svc.transcribe("a.webm", "lo")
    svc.last_used -= 7200
    svc._lock.acquire()  # a transcription is running
    try:
        start = time.monotonic()
        assert svc.unload_if_idle(60) is False
        assert time.monotonic() - start < 0.1  # returned at once instead of blocking
        assert svc.status()["loaded"] is True
    finally:
        svc._lock.release()
    assert svc.unload_if_idle(60) is True


async def test_event_loop_stays_free_during_idle_check(client):
    """The idle task runs its checks in a thread, so /api/health answers while a model is busy."""
    import asyncio

    from app.main import _unload_idle_once

    class Busy:
        def unload_if_idle(self, seconds):
            time.sleep(0.5)  # as if blocked by a long transcription
            return False

    client.app.state.whisper = client.app.state.tts = Busy()
    task = asyncio.create_task(asyncio.to_thread(_unload_idle_once, client.app))
    await asyncio.sleep(0.05)
    start = time.monotonic()
    await asyncio.sleep(0)  # the loop is not blocked by the check
    assert time.monotonic() - start < 0.1
    await task


def test_segments_rated_as_no_speech_are_dropped(tmp_path):
    downloaded(tmp_path)

    class NoisyModel:
        def transcribe(self, path, **kw):
            segs = [
                types.SimpleNamespace(text=" ສະບາຍດີ ", no_speech_prob=0.3),
                types.SimpleNamespace(text=" ขอบคุณครับ ", no_speech_prob=0.95),  # invented from noise
            ]
            return iter(segs), types.SimpleNamespace(language="lo")

    svc = WhisperService(tmp_path, size=lambda: "small", free_vram_bytes=lambda: None, loader=lambda *a: NoisyModel())
    assert svc.transcribe("a.webm", "lo")["text"] == "ສະບາຍດີ"


# --- Phase 17 item 136: the Lao model (BuzzASR/lao) through transformers -----------------------


def test_the_lao_model_is_pinned_and_downloaded_from_its_own_repo():
    assert models.repo_for("whisper", "lao-buzzasr") == "BuzzASR/lao"
    assert models.REVISIONS["BuzzASR/lao"] == models.LAO_ASR_REVISION
    assert models.repo_for("whisper", "small") == "Systran/faster-whisper-small"


def test_the_lao_model_uses_the_transformers_loader_on_gpu_or_cpu(tmp_path):
    downloaded(tmp_path, "lao-buzzasr")
    hf_loads: list[str] = []

    def hf_loader(path, device):
        hf_loads.append(device)
        return FakeModel(device)

    def never(*_):
        raise AssertionError("faster-whisper must not load the Lao model")

    s = WhisperService(tmp_path, size=lambda: "lao-buzzasr", free_vram_bytes=lambda: 8 * GB, loader=never,
                       hf_loader=hf_loader, torch_cuda=lambda: True)  # fmt: skip
    assert s.transcribe("a.wav", "lo")["device"] == "cuda" and hf_loads == ["cuda"]
    # the voice extra's PyTorch is a CPU build: the CPU is used, and the page says why
    cpu = WhisperService(tmp_path, size=lambda: "lao-buzzasr", free_vram_bytes=lambda: 8 * GB, loader=never,
                         hf_loader=hf_loader, torch_cuda=lambda: False)  # fmt: skip
    assert cpu.transcribe("a.wav", "lo")["device"] == "cpu"
    assert cpu.status()["fallback_reason"] == "TORCH_CPU_ONLY"


def test_hf_whisper_reads_long_audio_in_30_second_parts(monkeypatch):
    import faster_whisper.audio
    import numpy as np
    import torch

    from app.voice import stt

    generated: list[dict] = []

    class Processor:
        @classmethod
        def from_pretrained(cls, path, local_files_only):
            assert local_files_only  # never the network
            return cls()

        def __call__(self, part, sampling_rate, return_tensors):
            return types.SimpleNamespace(input_features=torch.zeros(1, 80, 10) + len(part))

        def batch_decode(self, ids, skip_special_tokens):
            return [f"ສ່ວນ{len(generated)}"]

    class Model:
        @classmethod
        def from_pretrained(cls, path, torch_dtype, local_files_only):
            assert local_files_only
            m = cls()
            m.dtype = torch_dtype
            return m

        def to(self, device):
            raise AssertionError("a CPU model is not moved again")

        def eval(self):
            return self

        def generate(self, feats, **kw):
            generated.append(kw)
            return torch.zeros(1, 3, dtype=torch.long)

    fake = types.SimpleNamespace(WhisperProcessor=Processor, WhisperForConditionalGeneration=Model)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(faster_whisper.audio, "decode_audio", lambda path, sampling_rate: np.zeros(int(65 * 16000)))
    m = stt.HFWhisper("x", "cpu")
    assert m.dtype == torch.float32
    segments, info = m.transcribe("a.wav", language="lo")
    assert len(generated) == 3 and info.language == "lo"  # 30 + 30 + 5 seconds
    assert segments[0].text == "ສ່ວນ1 ສ່ວນ2 ສ່ວນ3"
    assert generated[0] == {"num_beams": 1, "no_repeat_ngram_size": 3, "repetition_penalty": 1.2}


def test_a_saved_tiny_or_base_becomes_small(client):
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import SettingRow

    with Session(get_engine()) as s:
        s.merge(SettingRow(key="voice.whisper_model", value_json='"base"'))
        s.commit()
    assert client.get("/api/settings").json()["values"]["voice.whisper_model"] == "small"


def test_the_device_setting_picks_cpu_or_gpu(tmp_path):
    downloaded(tmp_path)
    choice = {"v": "cpu"}
    loader = Loader()
    svc = WhisperService(tmp_path, size=lambda: "small", free_vram_bytes=lambda: 8 * GB, loader=loader,
                         device=lambda: choice["v"])  # fmt: skip
    assert svc.transcribe("a.webm", "lo")["device"] == "cpu" and svc.status()["fallback_reason"] == "CPU_CHOSEN"
    # changed in Settings: loaded again on the GPU at the next request
    choice["v"] = "gpu"
    assert svc.transcribe("a.webm", "lo")["device"] == "cuda"
    assert loader.loads == [("cpu", "int8"), ("cuda", "int8_float16")]
    # "gpu" tries the GPU even when it looks full; "auto" would use the CPU
    low = WhisperService(tmp_path, size=lambda: "small", free_vram_bytes=lambda: 100 * 1024**2, loader=Loader(),
                         device=lambda: "gpu")  # fmt: skip
    assert low.transcribe("a.webm", "lo")["device"] == "cuda"
    auto = WhisperService(tmp_path, size=lambda: "small", free_vram_bytes=lambda: 100 * 1024**2, loader=Loader())
    assert auto.transcribe("a.webm", "lo")["device"] == "cpu" and auto.status()["fallback_reason"] == "VRAM_LOW"


def test_voice_engines_start_on_the_chosen_device(tmp_path):
    from app.voice import engines

    choice = {"v": "auto"}
    e = engines.Engines(tmp_path, device=lambda: choice["v"])
    first = e.get("omnivoice")
    assert first.device == "cuda:0" and e.get("omnivoice") is first
    choice["v"] = "cpu"
    again = e.get("omnivoice")
    assert again is not first and again.device == "cpu"


def test_the_wake_phrase_has_a_fast_multilingual_model_of_its_own(client, cfg, tmp_path):
    # BuzzASR is Lao only and slow: while it is chosen, a downloaded small model listens for the phrase
    assert models.wake_size(tmp_path, "lao-buzzasr") == "lao-buzzasr"  # nothing else downloaded
    downloaded(tmp_path, "small")
    assert models.wake_size(tmp_path, "lao-buzzasr") == "small"
    assert models.wake_size(tmp_path, "large-v3") == "large-v3"  # any other choice listens itself

    class Fake:
        def __init__(self, name):
            self.name = name

        def transcribe(self, path, lang, size=None, allowed=None):
            assert allowed in (None, ("lo", "th", "en"))
            return {"text": self.name, "language": "en", "device": "cpu"}

    client.app.state.whisper, client.app.state.wake_whisper = Fake("talk"), Fake("wake")
    assert client.post("/api/voice/transcribe?lang=auto", content=b"x").json()["text"] == "talk"
    assert client.post("/api/voice/transcribe?lang=auto&purpose=wake", content=b"x").json()["text"] == "wake"


def test_a_short_wake_sound_is_read_as_lao_thai_or_english_only(tmp_path, monkeypatch):
    import faster_whisper.audio

    downloaded(tmp_path)
    seen: list = []

    class Detecting(FakeModel):
        def detect_language(self, audio):
            # Whisper's own first guess for a short sound: Chinese
            return "zh", 0.4, [("zh", 0.4), ("ja", 0.2), ("en", 0.15), ("lo", 0.1), ("th", 0.05)]

        def transcribe(self, path, language=None, **kw):
            seen.append(language)
            return super().transcribe(path, language=language, **kw)

    monkeypatch.setattr(faster_whisper.audio, "decode_audio", lambda path: b"")
    svc = WhisperService(tmp_path, size=lambda: "small", free_vram_bytes=lambda: 8 * GB,
                         loader=lambda path, device, ct: Detecting(device))  # fmt: skip
    svc.transcribe("a.webm", "auto", None, ("lo", "th", "en"))
    svc.transcribe("a.webm", "auto")  # no limit: Whisper guesses on its own, as before
    assert seen == ["en", None]


def test_the_wake_phrase_language_can_be_fixed(client):
    calls: list = []

    class Fake:
        def __init__(self, name):
            self.name = name

        def transcribe(self, path, lang, size=None, allowed=None):
            calls.append((self.name, lang, allowed))
            return {"text": "x", "language": lang, "device": "cpu"}

    client.app.state.whisper, client.app.state.wake_whisper = Fake("talk"), Fake("wake")
    url = "/api/voice/transcribe?lang=auto&purpose=wake"
    client.post(url, content=b"x")  # automatic: Lao, Thai or English
    client.patch("/api/settings", json={"voice.wake_language": "en"})
    client.post(url, content=b"x")  # only English
    client.patch("/api/settings", json={"voice.wake_language": "lo", "voice.whisper_model": "lao-buzzasr"})
    client.post(url, content=b"x")  # only Lao: BuzzASR, the model you talk with, listens
    assert calls == [("wake", "auto", ("lo", "th", "en")), ("wake", "en", None), ("talk", "lo", None)]
    assert client.patch("/api/settings", json={"voice.wake_language": "zh"}).status_code == 400
