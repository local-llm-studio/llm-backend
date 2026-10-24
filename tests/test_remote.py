"""Phone over home Wi-Fi (threat model T-21)."""

import socket
import ssl
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app.errors import AppError
from app.main import create_app
from app.services import remote
from tests.conftest import PORT

PHONE_IP = "192.168.1.50"
PHONE_PORT = 8766


def test_what_a_phone_may_do():
    assert remote.allowed("GET", "/api/chats")
    assert remote.allowed("POST", "/api/chats/abc/messages")
    assert remote.allowed("POST", "/api/voice/transcribe")
    assert remote.allowed("POST", "/api/attachments")
    assert not remote.allowed("PATCH", "/api/settings")
    assert not remote.allowed("POST", "/api/knowledge/upload")
    for path in ("/api/agent", "/api/agent/calls/1/approve", "/api/remote", "/api/backup", "/api/extras/voice/install",
                 "/api/system/restart", "/api/connectors", "/api/myai", "/api/updates"):  # fmt: skip
        assert not remote.allowed("GET", path) and not remote.allowed("POST", path), path


def test_pairing_codes_are_single_use_expire_and_wrong_ones_are_limited(monkeypatch):
    p = remote.Pairing()
    code, ttl = p.new_code()
    assert ttl == remote.CODE_TTL_S and len(code) >= 16
    assert p.use(code) and not p.use(code)
    old, _ = p.new_code()
    clock = time.monotonic() + remote.CODE_TTL_S + 1
    monkeypatch.setattr(remote.time, "monotonic", lambda: clock)
    assert not p.use(old)
    p.bad.clear()  # the used and the expired code counted as wrong too
    for _ in range(remote.MAX_BAD_CODES):
        p.use("wrong")
    with pytest.raises(AppError) as e:
        p.use("wrong")
    assert e.value.code == "REMOTE_PAIRING_PAUSED"


def test_certificates_are_made_here_for_the_network_address(tmp_path):
    from cryptography import x509

    cert_file, key_file = remote.ensure_certificates(tmp_path, PHONE_IP)
    cert = x509.load_pem_x509_certificate(cert_file.read_bytes())
    ca = x509.load_pem_x509_certificate(remote.ca_path(tmp_path).read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert [str(ip) for ip in san.get_values_for_type(x509.IPAddress)] == [PHONE_IP]
    assert cert.issuer == ca.subject and ca.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
    assert (cert.not_valid_after_utc - cert.not_valid_before_utc).days <= 398
    fp = remote.ca_fingerprint(tmp_path)
    assert fp and len(fp.split(":")) == 32
    # same address: kept; new address: a new server certificate from the same authority
    assert remote.ensure_certificates(tmp_path, PHONE_IP)[0].read_bytes() == cert_file.read_bytes()
    other = x509.load_pem_x509_certificate(remote.ensure_certificates(tmp_path, "10.0.0.7")[0].read_bytes())
    assert other.issuer == ca.subject and remote.ca_fingerprint(tmp_path) == fp


@pytest.fixture
def phone_setup(cfg):
    """The app with the phone listener marked as running on PHONE_IP:PHONE_PORT (no real socket):
    one client as the PC (127.0.0.1) and one as a phone on the network address."""
    app = create_app(cfg, PORT)
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as pc:
        app.state.remote.ip, app.state.remote.port = PHONE_IP, PHONE_PORT
        phone = TestClient(app, base_url=f"https://{PHONE_IP}:{PHONE_PORT}")
        yield app, pc, phone


def _pair(app, phone) -> str:
    code, _ = app.state.remote.pairing.new_code()
    r = phone.get(f"/pair?c={code}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "Secure" in cookie and "SameSite=strict" in cookie
    return r.cookies[remote.COOKIE]


def test_a_phone_needs_pairing_then_may_only_chat(phone_setup):
    app, pc, phone = phone_setup
    r = phone.get("/api/chats")
    assert r.status_code == 401 and r.json()["error"]["code"] == "REMOTE_NOT_PAIRED"
    assert phone.get("/pair?c=wrong").status_code == 403
    key = _pair(app, phone)
    phone.cookies.set(remote.COOKIE, key)
    assert phone.get("/api/chats").status_code == 200
    chat = phone.post("/api/chats").json()
    assert phone.patch(f"/api/chats/{chat['id']}", json={"title": "From the phone"}).status_code == 200
    refused = phone.patch(f"/api/chats/{chat['id']}", json={"agent_mode": True}).json()
    assert refused["error"]["code"] == "REMOTE_PC_ONLY"
    assert phone.patch("/api/settings", json={"chat.auto_title": True}).status_code == 403
    assert phone.get("/api/agent").status_code == 403
    assert phone.get("/api/remote").status_code == 403
    # the device key is stored only as a hash
    devices = pc.get("/api/remote").json()["devices"]
    assert len(devices) == 1 and key not in str(devices)
    # removing the device on the PC signs the phone out at once
    pc.delete(f"/api/remote/devices/{devices[0]['id']}")
    assert phone.get("/api/chats").status_code == 401


def test_the_phone_listener_checks_host_and_origin_and_pc_routes_stay_local(phone_setup):
    app, pc, phone = phone_setup
    key = _pair(app, phone)
    phone.cookies.set(remote.COOKIE, key)
    assert phone.get("/api/chats", headers={"Host": "evil.example:8766"}).status_code == 403
    assert phone.get("/api/chats", headers={"Origin": "https://evil.example"}).status_code == 403
    assert phone.get("/api/chats", headers={"Origin": f"https://{PHONE_IP}:{PHONE_PORT}"}).status_code == 200
    # the pairing link and the certificate answer only on the phone listener
    assert pc.get("/pair?c=x").status_code == 404
    assert pc.get("/remote-ca.crt").status_code == 404
    # the PC's own requests are unchanged
    assert pc.get("/api/remote").status_code == 200


def test_pairing_needs_phone_access_on(client):
    assert client.post("/api/remote/pairing").json()["error"]["code"] == "REMOTE_OFF"
    status = client.get("/api/remote").json()
    assert status["enabled"] is False and status["running"] is False and status["port"] == 8766


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_real_https_listener_starts_pairs_and_stops(cfg, monkeypatch):
    """The second server really serves HTTPS with the PC's certificate (on 127.0.0.1 here)."""
    monkeypatch.setattr(remote, "lan_address", lambda: "127.0.0.1")
    app = create_app(cfg, PORT)
    with TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as pc:
        app.state.remote.port = _free_port()
        status = pc.post("/api/remote/start").json()
        assert status["running"] and status["url"] == f"https://127.0.0.1:{app.state.remote.port}"
        ca = str(remote.ca_path(cfg.data_dir))
        pairing = pc.post("/api/remote/pairing").json()
        assert pairing["qr_svg"].lstrip().startswith("<?xml") and "/pair?c=" in pairing["url"]
        with httpx.Client(verify=ssl.create_default_context(cafile=ca), base_url=status["url"], timeout=10) as phone:
            assert phone.get("/api/chats").status_code == 401
            r = phone.get(pairing["url"].replace(status["url"], ""), follow_redirects=False)
            assert r.status_code == 303
            phone.cookies.set(remote.COOKIE, r.cookies[remote.COOKIE])
            assert phone.get("/api/chats").status_code == 200
        assert pc.get("/api/settings").json()["values"]["remote.enabled"] is True
        assert pc.post("/api/remote/stop").json()["running"] is False
        assert pc.get("/api/settings").json()["values"]["remote.enabled"] is False


def test_the_fingerprint_is_none_without_the_remote_extra(tmp_path, monkeypatch):
    """The desktop app's own Python may lack cryptography: Settings must still open."""
    import sys

    remote.ca_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    remote.ca_path(tmp_path).write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "cryptography", None)  # import fails
    assert remote.ca_fingerprint(tmp_path) is None
