"""A smaller copy of a trained My AI model (llama-quantize): a new export next to the original,
registered when it can be; the original file and version stay. The program itself is faked."""

import json
import time
from pathlib import Path

import respx

from app.services import llama_server
from app.services import quantize as service
from tests.test_myai import _create, _export


class FakeQuantize:
    """Writes the output file like llama-quantize (argv: exe, input, output, type)."""

    calls: list[tuple] = []

    def __init__(self, *args, **kw):
        FakeQuantize.calls.append(args)
        Path(args[2]).write_bytes(b"GGUF small " + args[3].encode())
        self.returncode = 0

    async def communicate(self):
        return b"", b""

    def kill(self):
        pass


async def _fake_exec(*args, **kw):
    return FakeQuantize(*args, **kw)


def _install(client):
    exe = llama_server.engine_dir(client.app.state.llama.data_dir) / "llama-quantize.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"MZ")


def _wait(client):
    for _ in range(200):
        s = client.get("/api/quantize/status").json()
        if s["state"] != "running":
            return s
        time.sleep(0.05)
    raise AssertionError("still running")


@respx.mock
def test_a_smaller_copy_becomes_a_new_version_and_the_original_stays(client, monkeypatch, tmp_path):
    FakeQuantize.calls = []
    monkeypatch.setattr(service.asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(service.training_service, "llama_cpp_folder", lambda: tmp_path / "no-tools")
    ai = _create(client)
    record = _export(ai, quantization="f16")
    client.patch("/api/settings", json={"myai.engine": "builtin"})
    respx.get("http://localhost:1234/api/v1/models").respond(status_code=503)
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    url = f"/api/myai/{ai['id']}/runs/run-001/quantize"
    assert client.post(url, json={"quant": "q4_k_m"}).json()["error"]["code"] == "LLAMA_NOT_INSTALLED"
    _install(client)
    assert client.post(url, json={"quant": "q2"}).status_code == 422
    assert client.post(url, json={"quant": "q4_k_m"}).json()["state"] == "running"
    status = _wait(client)
    assert status["state"] == "done" and status["registered"] is True and status["new_run"] == "run-001-q4_k_m"
    exe, source, out, kind = FakeQuantize.calls[0]
    assert exe.endswith("llama-quantize.exe") and kind == "Q4_K_M" and out.endswith(".part")
    folder = Path(ai["folder"])
    copy = json.loads((folder / "versions" / "run-001-q4_k_m" / "version.json").read_text(encoding="utf-8"))
    assert copy["from_run"] == "run-001" and copy["quantization"] == "q4_k_m" and copy["file"].endswith("-Q4_K_M.gguf")
    assert (folder / record["file"]).read_bytes() == b"GGUF fake model"  # the original is untouched
    assert not list(folder.glob("*.part"))
    exports = {e["run"]: e for e in client.get(f"/api/myai/{ai['id']}/exports").json()}
    assert exports["run-001-q4_k_m"]["from_run"] == "run-001" and exports["run-001-q4_k_m"]["registered"] is True
    again = client.post(url, json={"quant": "q4_k_m"}).json()
    assert again["error"]["code"] == "QUANTIZE_EXISTS"  # never written over
    # the same size again is refused
    _export(ai, run="run-002", quantization="q4_k_m", content=b"GGUF other")
    r = client.post(f"/api/myai/{ai['id']}/runs/run-002/quantize", json={"quant": "q4_k_m"}).json()
    assert r["error"]["code"] == "QUANTIZE_SAME"


def test_copy_names_replace_the_old_size(tmp_path):
    assert service.copy_name(tmp_path / "eco-run-002-F16.gguf", "q4_k_m").name == "eco-run-002-Q4_K_M.gguf"
    assert service.copy_name(tmp_path / "eco.gguf", "q8_0").name == "eco-Q8_0.gguf"
