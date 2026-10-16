"""The preview sandbox page (PHASE11.md item 82, "Sandbox")."""


def test_preview_page_has_its_own_strict_headers(client):
    r = client.get("/api/sandbox/preview")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    csp = r.headers["content-security-policy"]
    assert "connect-src 'none'" in csp and "default-src 'none'" in csp and "frame-ancestors 'self'" in csp
    assert "'self'" not in csp.split("script-src")[1].split(";")[0]  # no scripts from anywhere
    assert r.headers["x-frame-options"] == "SAMEORIGIN"
    assert 'e.data.type !== "render"' in r.text


def test_the_sandbox_origin_cannot_call_the_api(client):
    # a sandboxed frame without allow-same-origin sends Origin: null
    r = client.get("/api/chats", headers={"Origin": "null"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "FORBIDDEN_ORIGIN"
