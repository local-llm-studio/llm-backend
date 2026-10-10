import pytest

from app import __version__
from app.errors import AppError
from app.security import validate_base_url


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "version": __version__, "port": 8765}


def test_same_origin_allowed(client):
    r = client.get("/api/health", headers={"Origin": "http://127.0.0.1:8765"})
    assert r.status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "http://evil.example"},
        {"Origin": "http://127.0.0.1:9999"},
        {"Host": "evil.example"},
        {"Host": "127.0.0.1:9999"},
    ],
)
def test_foreign_origin_or_host_rejected(client, headers):
    r = client.get("/api/health", headers=headers)
    assert r.status_code == 403
    assert r.json() == {"error": {"code": "FORBIDDEN_ORIGIN", "params": {}}}


def test_unknown_api_route_is_machine_readable(client):
    r = client.get("/api/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "NOT_FOUND"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:11434/", "http://localhost:11434"),
        ("http://127.0.0.1:1234", "http://127.0.0.1:1234"),
        ("http://[::1]:11434", "http://[::1]:11434"),
        ("https://LOCALHOST:8080/base/", "https://localhost:8080/base"),
    ],
)
def test_base_url_accepts_local(url, expected):
    assert validate_base_url(url, []) == expected


@pytest.mark.parametrize(
    ("url", "code"),
    [
        ("ftp://localhost:21", "INVALID_BASE_URL"),
        ("localhost:11434", "INVALID_BASE_URL"),
        ("http://user:pw@localhost:11434", "INVALID_BASE_URL"),
        ("http://localhost:99999", "INVALID_BASE_URL"),
        ("http://192.168.1.10:11434", "HOST_NOT_ALLOWED"),
        ("http://example.com", "HOST_NOT_ALLOWED"),
    ],
)
def test_base_url_rejects(url, code):
    with pytest.raises(AppError) as e:
        validate_base_url(url, [])
    assert e.value.code == code


def test_base_url_allowlist():
    assert validate_base_url("http://gpu-box:11434", ["gpu-box"]) == "http://gpu-box:11434"
