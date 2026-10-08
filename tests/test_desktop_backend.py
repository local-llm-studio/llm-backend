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
    assert set(s["extras"]) == {"voice", "rag", "translate", "agent"} and s["job"] is None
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
