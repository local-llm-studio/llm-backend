"""Update check: off by default, only the version is sent, SHA-256 verified, no silent install."""

import hashlib
import time

import httpx
import pytest

from app import __version__
from app.errors import AppError
from app.services import updates as service

INSTALLER = b"MZ fake installer bytes" * 1000
GOOD_SUMS = f"{hashlib.sha256(INSTALLER).hexdigest()}  LocalLLMStudio-Setup.exe\n"


def release(version="9.9.9", sums=True):
    assets = [
        {
            "name": "LocalLLMStudio-Setup.exe",
            "size": len(INSTALLER),
            "browser_download_url": "https://github.com/Tompmk/local-llm-studio-download/releases/download/v9.9.9/LocalLLMStudio-Setup.exe",
        }
    ]
    if sums:
        assets.append(
            {
                "name": "SHA256SUMS",
                "browser_download_url": "https://github.com/Tompmk/local-llm-studio-download/releases/download/v9.9.9/SHA256SUMS",
            }
        )
    return {
        "tag_name": f"v{version}",
        "body": "Faster replies.",
        "html_url": "https://github.com/x/releases/v9.9.9",
        "assets": assets,
    }


def transport(rel, sums_text=GOOD_SUMS, seen=None):
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        path = request.url.path
        if path.endswith("/releases/latest"):
            return httpx.Response(200, json=rel)
        if path.endswith("/SHA256SUMS"):
            return httpx.Response(200, text=sums_text)
        if request.url.host == "github.com" and path.endswith(".exe"):
            # GitHub redirects downloads to its file host.
            return httpx.Response(302, headers={"location": "https://objects.githubusercontent.com/x/setup.exe"})
        if request.url.host == "objects.githubusercontent.com":
            return httpx.Response(200, content=INSTALLER)
        return httpx.Response(404)

    return httpx.MockTransport(handle)


def use(client, t):
    client.app.state.update_transport = t
    client.app.state.updater.transport = t


def wait(client):
    end = time.monotonic() + 5
    while (d := client.get("/api/updates").json()["download"])["state"] == "running" and time.monotonic() < end:
        time.sleep(0.02)
    return d


def test_off_by_default(client):
    assert client.get("/api/settings").json()["values"]["updates.enabled"] is False
    assert client.post("/api/updates/check").json()["error"]["code"] == "UPDATES_DISABLED"
    assert (
        client.patch("/api/settings", json={"updates.feed_url": "http://evil.example/feed"}).json()["error"]["code"]
        == "INVALID_SETTING"
    )


def test_check_sends_only_the_version(client):
    seen = []
    use(client, transport(release(), seen=seen))
    client.patch("/api/settings", json={"updates.enabled": True})
    r = client.post("/api/updates/check").json()["release"]
    assert (r["version"], r["newer"], r["notes"]) == ("9.9.9", True, "Faster replies.")
    req = seen[0]
    assert req.headers["user-agent"] == f"LocalLLMStudio/{__version__}" and "cookie" not in req.headers
    assert req.url.query == b"" and req.content == b""


def test_download_is_verified_and_install_needs_a_backup_first(client, cfg):
    use(client, transport(release()))
    client.patch("/api/settings", json={"updates.enabled": True})
    client.post("/api/updates/check")
    assert client.post("/api/updates/prepare").json()["error"]["code"] == "UPDATE_NOT_READY"
    client.post("/api/updates/download")
    d = wait(client)
    assert d["state"] == "verified" and d["done_bytes"] == len(INSTALLER)
    assert open(d["path"], "rb").read() == INSTALLER
    # not while a model is training: installing closes the app and the run with it
    training = client.app.state.training
    busy, training.busy = training.busy, lambda: True
    assert client.post("/api/updates/prepare").json()["error"]["code"] == "UPDATE_TRAINING_RUNNING"
    training.busy = busy
    r = client.post("/api/updates/prepare").json()
    assert r["installer"] == d["path"] and r["backup"].endswith("-before-update.zip")


def test_bad_checksum_and_missing_checksum_are_refused(client):
    use(client, transport(release(), sums_text="0" * 64 + "  LocalLLMStudio-Setup.exe\n"))
    client.patch("/api/settings", json={"updates.enabled": True})
    client.post("/api/updates/check")
    client.post("/api/updates/download")
    d = wait(client)
    assert (d["state"], d["error_code"], d["path"]) == ("error", "UPDATE_CHECKSUM_MISMATCH", None)
    use(client, transport(release(sums=False)))
    client.post("/api/updates/check")
    assert client.post("/api/updates/download").json()["error"]["code"] == "UPDATE_NO_CHECKSUM"


def test_not_newer_and_foreign_hosts(client):
    use(client, transport(release(version=__version__)))
    client.patch("/api/settings", json={"updates.enabled": True})
    assert client.post("/api/updates/check").json()["release"]["newer"] is False
    assert client.post("/api/updates/download").json()["error"]["code"] == "UPDATE_NOT_NEWER"
    rel = release()
    rel["assets"][0]["browser_download_url"] = "https://evil.example/setup.exe"
    with pytest.raises(AppError) as e:
        service.Updater(client.app.state.cfg.data_dir / "u").start(service.parse_release(rel))
    assert e.value.code == "UPDATE_BAD_SOURCE"


def test_helpers():
    assert service.version_tuple("v0.10.2") > service.version_tuple("0.9.9")
    assert service.expected_hash(f"{'a' * 64} *LocalLLMStudio-Setup.exe") == "a" * 64
    assert service.expected_hash("junk") is None


def test_keeps_the_newest_two_installers(tmp_path):
    u = service.Updater(tmp_path)
    for v in ("0.1.0", "0.2.0", "0.10.0"):
        (tmp_path / v).mkdir()
        (tmp_path / v / "LocalLLMStudio-Setup.exe").write_bytes(b"x")
    u._prune()
    assert sorted(d.name for d in tmp_path.iterdir()) == ["0.10.0", "0.2.0"]
