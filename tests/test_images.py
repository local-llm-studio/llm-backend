"""Image generation with stable-diffusion.cpp (PHASE12.md item 99)."""

import hashlib
import io
import zipfile

import httpx
import pytest
import respx

from app.errors import AppError
from app.services import images

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


def zip_of(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, d in files.items():
            z.writestr(n, d)
    return buf.getvalue()


def test_unzip_refuses_paths_out_of_the_folder(tmp_path):
    for bad in ("../evil.exe", "/abs.exe", "C:/x.exe"):
        p = tmp_path / "a.zip"
        p.write_bytes(zip_of({bad: b"x"}))
        with pytest.raises(AppError) as e:
            images.safe_extract(p, tmp_path / "out")
        assert e.value.params["reason"] == "unsafe_name", bad
    p.write_bytes(zip_of({"sd-cli.exe": b"x", "lib/a.dll": b"y"}))
    images.safe_extract(p, tmp_path / "ok")
    assert (tmp_path / "ok" / "lib" / "a.dll").read_bytes() == b"y"


def test_the_command_is_an_argument_list_with_the_model_defaults(tmp_path):
    cmd = images.command(tmp_path, "sd15", 'cat; rm -rf "/"', "", 512, 0, 42, tmp_path / "o.png")
    assert cmd[0].endswith("sd-cli.exe") and cmd[cmd.index("--prompt") + 1] == 'cat; rm -rf "/"'
    assert cmd[cmd.index("--steps") + 1] == "20" and cmd[cmd.index("--cfg-scale") + 1] == "7.0"
    turbo = images.command(tmp_path, "sdxl-turbo", "x", "", 512, 0, 1, tmp_path / "o.png")
    assert turbo[turbo.index("--steps") + 1] == "4" and "--offload-to-cpu" in turbo


@respx.mock
async def test_setup_keeps_only_files_with_the_pinned_checksum(tmp_path, monkeypatch):
    engine = zip_of({"sd-cli.exe": b"program", "ggml.dll": b"lib"})
    model = b"weights"
    monkeypatch.setitem(images.ENGINE, "sha256", hashlib.sha256(engine).hexdigest())
    monkeypatch.setitem(images.MODELS["sd15"], "sha256", hashlib.sha256(model).hexdigest())
    respx.get(images.ENGINE["url"]).mock(return_value=httpx.Response(200, content=engine))
    model_route = respx.get(images.MODELS["sd15"]["url"]).mock(return_value=httpx.Response(200, content=b"tampered"))
    setup = images.ImageSetup(tmp_path)
    setup.start("sd15")
    await setup.wait()
    assert setup.progress["state"] == "failed" and setup.progress["error"]["params"]["reason"] == "checksum"
    assert setup.status()["engine"] is True and setup.status()["models"] == []
    model_route.mock(return_value=httpx.Response(200, content=model))
    setup.start("sd15")
    await setup.wait()
    assert setup.status()["models"] == ["sd15"]


def test_a_picture_becomes_an_answer_with_the_image(client, cfg, monkeypatch):
    async def fake(data_dir, key, prompt, negative, size, steps, seed):
        assert prompt == "a cat in Vientiane" and size == 512
        return PNG

    monkeypatch.setattr(images, "engine_installed", lambda d: True)
    monkeypatch.setattr(images, "installed_models", lambda d: ["sd15"])
    monkeypatch.setattr(images, "generate", fake)
    chat = client.post("/api/chats").json()
    out = client.post(f"/api/chats/{chat['id']}/images", json={"prompt": "a cat in Vientiane", "seed": 7}).json()
    question, answer = out["messages"][-2:]
    assert question["content"] == "a cat in Vientiane" and answer["status"] == "complete"
    assert answer["content"] == "Stable Diffusion 1.5 · seed 7"
    (a,) = answer["attachments"]
    assert a["kind"] == "image" and client.get(f"/api/attachments/{a['id']}").content == PNG


def test_no_picture_without_the_setup_or_with_a_bad_size(client):
    chat = client.post("/api/chats").json()
    r = client.post(f"/api/chats/{chat['id']}/images", json={"prompt": "x"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "IMAGE_NOT_INSTALLED"
    assert client.post(f"/api/chats/{chat['id']}/images", json={"prompt": "x", "size": 999}).status_code == 400


@respx.mock
def test_a_thai_request_is_drawn_from_an_english_description(client, monkeypatch):
    import json

    from tests.test_knowledge import OLLAMA, ollama_reply

    given = {}

    async def fake(data_dir, key, prompt, negative, size, steps, seed):
        given["prompt"] = prompt
        return PNG

    monkeypatch.setattr(images, "engine_installed", lambda d: True)
    monkeypatch.setattr(images, "installed_models", lambda d: ["sd15"])
    monkeypatch.setattr(images, "generate", fake)
    route = respx.post(f"{OLLAMA}/api/chat").mock(
        return_value=ollama_reply('<think>x</think>\n"a cute cat, soft light"')
    )
    respx.post(f"{OLLAMA}/api/generate").respond(json={})  # unloading the chat model
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "a:1b"})
    out = client.post(f"/api/chats/{chat['id']}/images", json={"prompt": "สร้างรูปแมวน่ารัก", "seed": 3}).json()
    assert given["prompt"] == "a cute cat, soft light"
    assert json.loads(route.calls[0].request.content)["messages"][1]["content"] == "สร้างรูปแมวน่ารัก"
    question, answer = out["messages"][-2:]
    assert question["content"] == "สร้างรูปแมวน่ารัก"
    assert answer["content"].endswith("Prompt: a cute cat, soft light")


def test_a_failed_picture_keeps_what_the_program_said(client, monkeypatch):
    async def fail(*a):
        raise AppError("IMAGE_FAILED", reason="image_program", detail="ggml_vulkan: out of memory")

    monkeypatch.setattr(images, "engine_installed", lambda d: True)
    monkeypatch.setattr(images, "installed_models", lambda d: ["sd15"])
    monkeypatch.setattr(images, "generate", fail)
    chat = client.post("/api/chats").json()
    out = client.post(f"/api/chats/{chat['id']}/images", json={"prompt": "a cat"}).json()
    answer = out["messages"][-1]
    assert answer["status"] == "error" and answer["error_code"] == "IMAGE_FAILED"
    assert answer["error_params"] == {"reason": "image_program", "detail": "ggml_vulkan: out of memory"}


@respx.mock
def test_a_chat_model_that_could_not_be_unloaded_is_named_on_failure(client, monkeypatch):
    async def fail(*a):
        raise AppError("IMAGE_FAILED", reason="image_program", detail="out of memory")

    monkeypatch.setattr(images, "engine_installed", lambda d: True)
    monkeypatch.setattr(images, "installed_models", lambda d: ["sd15"])
    monkeypatch.setattr(images, "generate", fail)
    respx.post("http://localhost:11434/api/generate").respond(500, json={"error": "busy"})
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "a:1b"})
    out = client.post(f"/api/chats/{chat['id']}/images", json={"prompt": "a cat"}).json()
    assert out["messages"][-1]["error_params"]["chat_model"] == "a:1b"
