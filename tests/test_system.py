"""GET /api/system: real readings where possible, explicit 'unavailable' otherwise, 2 s cache."""

import sys
import types

from app import system


def test_system_shape(client, cfg):
    data = client.get("/api/system").json()
    assert set(data) == {"cpu", "ram", "gpu", "disks", "voice"}
    assert data["ram"]["status"] == "ok" and data["ram"]["total_bytes"] > 0
    assert data["cpu"]["status"] == "ok" and data["cpu"]["threads"] >= 1
    assert data["disks"][0]["label"] == "data" and data["disks"][0]["status"] == "ok"
    assert data["gpu"]["status"] in ("ok", "unavailable")
    if data["gpu"]["status"] == "unavailable":
        assert data["gpu"]["reason"]


def test_gpu_unavailable_never_reports_zero(monkeypatch):
    fake = types.SimpleNamespace(nvmlInit=lambda: (_ for _ in ()).throw(RuntimeError("no driver")))
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    assert system.gpu_info() == {"status": "unavailable", "reason": "NO_NVIDIA_GPU"}


def test_gpu_missing_optional_readings_are_none(monkeypatch):
    def fail(*_):
        raise RuntimeError("not supported")

    fake = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: "h",
        nvmlDeviceGetName=lambda h: b"Test GPU",
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(total=16 * 2**30, used=2**30),
        nvmlDeviceGetUtilizationRates=fail,
        nvmlDeviceGetTemperature=fail,
        NVML_TEMPERATURE_GPU=0,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    gpu = system.gpu_info()
    assert gpu["name"] == "Test GPU" and gpu["vram_total_bytes"] == 16 * 2**30
    assert gpu["utilization_percent"] is None and gpu["temperature_c"] is None
    assert system.free_vram_bytes() == 15 * 2**30


def test_unreadable_disk(tmp_path, monkeypatch):
    def boom(_):
        raise OSError("denied")

    monkeypatch.setattr(system.shutil, "disk_usage", boom)
    d = system.disk_info("ollama", tmp_path / "missing" / "models")
    assert d["status"] == "unavailable" and d["reason"] == "READ_FAILED"


def test_cache_reuses_value_within_ttl():
    calls = []
    cache = system.SystemCache(ttl=60)
    build = lambda: calls.append(1) or {"n": len(calls)}  # noqa: E731
    assert cache.get(build) == {"n": 1}
    assert cache.get(build) == {"n": 1}
    cache.ttl = 0
    assert cache.get(build) == {"n": 2}


def test_lmstudio_folder_follows_its_settings(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from app import system

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert system._lmstudio_folder() == tmp_path / ".lmstudio" / "models"
    (tmp_path / ".lmstudio").mkdir()
    settings = json.dumps({"downloadsFolder": "E:\\Models"})
    (tmp_path / ".lmstudio" / "settings.json").write_text(settings, encoding="utf-8")
    assert system._lmstudio_folder() == Path("E:/Models")
    (tmp_path / ".lmstudio" / "settings.json").write_text("not json", encoding="utf-8")
    assert system._lmstudio_folder() == tmp_path / ".lmstudio" / "models"


def test_restart_needs_the_real_server_and_no_running_job(client):
    # TestClient runs the app without run()'s server
    assert client.post("/api/system/restart").json()["error"]["code"] == "RESTART_UNAVAILABLE"
    client.app.state.setup.current = type("T", (), {"status": "running"})()
    assert client.post("/api/system/restart").json()["error"]["code"] == "RESTART_BUSY"
    client.app.state.setup.current = None


def test_restart_stops_the_server_and_marks_it(client):
    import time

    server = type("S", (), {"should_exit": False})()
    client.app.state.server = server
    assert client.post("/api/system/restart").json() == {"restarting": True}
    time.sleep(0.8)
    assert server.should_exit is True and client.app.state.restart is True


def test_restart_after_exit_starts_a_new_backend_unless_the_desktop_does(monkeypatch):
    import subprocess

    import pytest

    from app import main

    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: started.append(argv))
    monkeypatch.delenv("LLS_DESKTOP", raising=False)
    with pytest.raises(SystemExit) as e:
        main.restart_after_exit()
    assert e.value.code == main.RESTART_EXIT_CODE and started[0][-2:] == ["-m", "app.main"]
    monkeypatch.setenv("LLS_DESKTOP", "1")
    with pytest.raises(SystemExit):
        main.restart_after_exit()
    assert len(started) == 1  # the desktop shell starts it again itself
