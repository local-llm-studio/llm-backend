"""Backend parts of the desktop app (Phase 7 item 33): CSP, desktop settings, extras installer."""

import time
import tomllib
from pathlib import Path

from app import extras


def test_strict_csp_on_pages_but_routes_keep_their_own(client):
    r = client.get("/api/health")
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
    img = client.post(
        "/api/attachments", params={"filename": "a.png"}, content=b"\x89PNG\r\n\x1a\n" + b"\0" * 20
    ).json()
    r = client.get(f"/api/attachments/{img['id']}")
    assert r.headers["content-security-policy"] == "default-src 'none'"  # the stricter one stays


def test_desktop_settings(client):
    v = client.get("/api/settings").json()["values"]
    assert (
        v["desktop.close_to_tray"],
        v["desktop.start_with_windows"],
        v["desktop.mic_shortcut"],
        v["app.setup_done"],
    ) == (
        True,
        False,
        "Ctrl+Alt+M",
        False,
    )
    for ok in ("Ctrl+Shift+F9", "Alt+Space", ""):
        assert client.patch("/api/settings", json={"desktop.mic_shortcut": ok}).status_code == 200
    for bad in ("M", "Ctrl+", "Ctrl+Alt+Delete", "Ctrl+Alt+M; rm -rf"):
        assert (
            client.patch("/api/settings", json={"desktop.mic_shortcut": bad}).json()["error"]["code"]
            == "INVALID_SETTING"
        )


def test_extras_match_pyproject():
    toml = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    optional = toml["project"]["optional-dependencies"]
    for name, e in extras.EXTRAS.items():
        assert e["packages"] == [p.split("#")[0].strip() for p in optional[name]], name


def test_install_runs_the_fixed_list_once_at_a_time(client):
    calls = []

    def fake_pip(packages, out):
        calls.append(packages)
        out.append("Successfully installed sqlite-vec")
        time.sleep(0.2)
        return 0

    client.app.state.installer = extras.Installer(runner=fake_pip)
    s = client.get("/api/extras").json()
    # Phase 14 added ocr, remote and browser
    assert set(s["extras"]) == {"voice", "rag", "translate", "agent", "ocr", "remote", "browser"} and s["job"] is None
    r = client.post("/api/extras/rag/install").json()
    assert r["job"]["state"] == "running"
    assert client.post("/api/extras/voice/install").json()["error"]["code"] == "INSTALL_BUSY"
    assert client.post("/api/extras/evil;rm/install").json()["error"]["code"] == "UNKNOWN_EXTRA"
    end = time.monotonic() + 5
    while client.get("/api/extras").json()["job"]["state"] == "running" and time.monotonic() < end:
        time.sleep(0.05)
    job = client.get("/api/extras").json()["job"]
    assert job["state"] == "done" and job["log"] == ["Successfully installed sqlite-vec"]
    assert calls == [["sqlite-vec>=0.1.6", "pypdf>=5.0", "defusedxml>=0.7"]]


def test_the_page_is_never_kept_in_the_cache_but_assets_may_be(tmp_path):
    # a new install brings new asset names: an old cached page would load the old app
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.main import _mount_frontend

    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html>app</html>", encoding="utf-8")
    (tmp_path / "assets" / "index-abc.js").write_text("x", encoding="utf-8")
    app = FastAPI()
    _mount_frontend(app, tmp_path)
    web = TestClient(app)
    for path in ("/", "/index.html", "/chat/123"):
        r = web.get(path)
        assert r.text == "<html>app</html>" and r.headers["cache-control"] == "no-cache", path
    assert "cache-control" not in web.get("/assets/index-abc.js").headers


def test_desktop_extras_go_to_the_data_folder_so_a_new_install_keeps_them(tmp_path, monkeypatch):
    # The desktop shell sets EXTRAS_DIR (DATA_DIR/python-extras/cp311); a developer's venv has none
    monkeypatch.delenv("EXTRAS_DIR", raising=False)
    assert extras.pip_target() == []
    target = tmp_path / "python-extras" / "cp311"
    monkeypatch.setenv("EXTRAS_DIR", str(target))
    assert extras.pip_target() == ["--upgrade", "--target", str(target)] and target.is_dir()
    seen: list[list[str]] = []

    class FakePopen:
        def __init__(self, cmd, **kw):
            seen.append(cmd)
            self.stdout = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def wait(self):
            return 0

    monkeypatch.setattr(extras.subprocess, "Popen", FakePopen)
    assert extras.Installer()._pip(["send2trash>=1.8"], []) == 0
    assert seen[0][-4:] == ["--upgrade", "--target", str(target), "send2trash>=1.8"]


def test_a_hanging_thread_cannot_keep_the_backend_alive(tmp_path, monkeypatch):
    """After shutdown began, the watchdog writes every thread's stack and ends the process."""
    import threading

    from fastapi import FastAPI

    from app import main

    exits = []
    done = threading.Event()

    def fake_exit(code):
        exits.append(code)
        done.set()

    monkeypatch.setattr(main.os, "_exit", fake_exit)
    stuck = threading.Event()
    threading.Thread(target=stuck.wait, name="stuck-worker", daemon=True).start()
    app = FastAPI()
    main.start_exit_watchdog(tmp_path, app, seconds=0.1)
    assert done.wait(5)
    stuck.set()
    assert exits == [0]
    log = (tmp_path / main.HANG_LOG).read_text(encoding="utf-8")
    assert "still running" in log and "Thread" in log and "wait" in log


def test_apps_made_in_tests_do_not_arm_the_watchdog(client):
    assert not getattr(client.app.state, "exit_watchdog", False)


def test_the_watchdog_is_armed_before_shutdown_steps_that_fail(cfg, monkeypatch):
    """A step that fails (or a second Ctrl+C in one) must not keep the process alive: the watchdog
    is armed first, and the other steps still run."""
    from fastapi.testclient import TestClient

    from app import main

    armed: list[bool] = []
    monkeypatch.setattr(main, "start_exit_watchdog", lambda data_dir, app: armed.append(True))
    app = main.create_app(cfg, 8799)
    with TestClient(app, base_url="http://127.0.0.1:8799"):
        app.state.exit_watchdog = True

        async def broken():
            raise RuntimeError("phone listener failed to stop")

        stopped: list[str] = []
        monkeypatch.setattr(app.state.remote, "stop", broken)
        monkeypatch.setattr(app.state.voice_engines, "shutdown", lambda: stopped.append("voice"))
    assert armed == [True] and stopped == ["voice"]


def test_the_watchdog_is_armed_once(tmp_path, monkeypatch):
    """Shutdown and the end of run() both arm it (a second Ctrl+C skips the shutdown): one timer."""
    from fastapi import FastAPI

    from app import main

    monkeypatch.setattr(main.os, "_exit", lambda code: None)
    app = FastAPI()
    first = main.start_exit_watchdog(tmp_path, app, seconds=30)
    assert main.start_exit_watchdog(tmp_path, app, seconds=30) is first
    first.cancel()
