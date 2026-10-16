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


# --- Python (item 85) -----------------------------------------------------------------------

import hashlib  # noqa: E402
import json  # noqa: E402

import httpx  # noqa: E402
import respx  # noqa: E402

from app.services import pyodide as pyodide_service  # noqa: E402


def _install(data_dir, files: dict[str, bytes]):
    d = pyodide_service.folder(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (d / name).write_bytes(data)


LOCK = {
    "info": {},
    "packages": {
        "numpy": {"file_name": "numpy-1-wasm.whl", "sha256": "", "depends": []},
        "pandas": {"file_name": "pandas-1-wasm.whl", "sha256": "", "depends": ["numpy", "six"]},
        "matplotlib": {"file_name": "mpl-1-wasm.whl", "sha256": "", "depends": ["numpy"]},
        "six": {"file_name": "six-1-any.whl", "sha256": "", "depends": []},
        "sympy": {"file_name": "sympy-1-any.whl", "sha256": "", "depends": []},
    },
}


def test_python_frame_names_this_server_and_allows_only_pyodide_needs(client):
    r = client.get("/api/sandbox/python")
    csp = r.headers["content-security-policy"]
    assert "connect-src 'self' http://127.0.0.1:8765" in csp and "worker-src blob:" in csp
    assert "frame-ancestors 'self'" in csp and r.headers["x-frame-options"] == "SAMEORIGIN"
    assert "worker.terminate()" in r.text


def test_pyodide_files_only_from_the_pinned_list_and_only_they_accept_origin_null(client, cfg):
    app_data_dir = cfg.data_dir
    _install(
        app_data_dir,
        {
            "pyodide-lock.json": json.dumps(LOCK).encode(),
            "pyodide.js": b"js",
            "six-1-any.whl": b"w",
            "sympy-1-any.whl": b"x",
        },
    )
    r = client.get("/api/sandbox/pyodide/pyodide.js", headers={"Origin": "null"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"
    assert r.headers["content-type"].startswith("text/javascript")
    assert client.get("/api/sandbox/pyodide/six-1-any.whl", headers={"Origin": "null"}).status_code == 200
    # a file that is there but not needed by the pinned packages, and a path out of the folder
    assert client.get("/api/sandbox/pyodide/sympy-1-any.whl").status_code == 404
    assert client.get("/api/sandbox/pyodide/..%2Fapp.db").status_code == 404
    # Origin: null reaches nothing else, not even the sandbox's other routes
    assert client.get("/api/sandbox/python/status", headers={"Origin": "null"}).status_code == 403
    assert client.post("/api/sandbox/pyodide/pyodide.js", headers={"Origin": "null"}).status_code == 403


@respx.mock
async def test_download_keeps_only_files_with_the_pinned_checksum(tmp_path, monkeypatch):
    lock = json.dumps(LOCK).encode()
    monkeypatch.setattr(
        pyodide_service,
        "CORE",
        {
            "pyodide-lock.json": (hashlib.sha256(lock).hexdigest(), len(lock)),
            "pyodide.js": (hashlib.sha256(b"good").hexdigest(), 4),
        },
    )
    good = {"numpy-1-wasm.whl": b"n", "pandas-1-wasm.whl": b"p", "mpl-1-wasm.whl": b"m", "six-1-any.whl": b"s"}
    for name, data in good.items():
        LOCK["packages"][next(k for k, v in LOCK["packages"].items() if v["file_name"] == name)]["sha256"] = (
            hashlib.sha256(data).hexdigest()
        )
    lock = json.dumps(LOCK).encode()
    monkeypatch.setitem(pyodide_service.CORE, "pyodide-lock.json", (hashlib.sha256(lock).hexdigest(), len(lock)))
    respx.get(pyodide_service.BASE_URL + "pyodide-lock.json").mock(return_value=httpx.Response(200, content=lock))
    js = respx.get(pyodide_service.BASE_URL + "pyodide.js").mock(return_value=httpx.Response(200, content=b"evil"))
    for name, data in good.items():
        respx.get(pyodide_service.BASE_URL + name).mock(return_value=httpx.Response(200, content=data))
    setup = pyodide_service.PyodideSetup(tmp_path)
    setup.start()
    await setup.wait()
    assert setup.progress["state"] == "failed" and setup.progress["error"]["params"]["reason"] == "checksum"
    assert not (pyodide_service.folder(tmp_path) / "pyodide.js").exists() and not setup.status()["installed"]
    js.mock(return_value=httpx.Response(200, content=b"good"))
    setup.start()
    await setup.wait()
    assert setup.progress["state"] == "done" and setup.status()["installed"] is True
    assert "sympy-1-any.whl" not in pyodide_service.allowed_files(tmp_path)
