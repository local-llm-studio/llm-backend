"""The built-in engine for My AI (llama.cpp's llama-server): settings, download checks, the
server's command line and life cycle, and chats that answer through it without LM Studio or
Ollama. The real program is never started here: Popen and the server's HTTP are faked."""

import io
import json
import zipfile

import httpx
import pytest
import respx

from app.errors import AppError
from app.services import llama_server
from tests.test_myai import _create, _export

SSE = (
    'data: {"choices":[{"delta":{"content":"Sabaidee"}}]}\n\n'
    'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":2}}\n\n'
    "data: [DONE]\n\n"
)


class FakeProc:
    def __init__(self, args, **kw):
        self.args, self.env, self.killed = args, kw.get("env") or {}, False
        FakeProc.started.append(self)

    def poll(self):
        return 0 if self.killed else None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


FakeProc.started = []


@pytest.fixture
def fake_server(client, monkeypatch, tmp_path):
    """The program counts as installed; Popen is faked and /health answers at once."""
    FakeProc.started = []
    exe = llama_server.engine_dir(client.app.state.llama.data_dir) / "llama-server.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(llama_server.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(llama_server, "free_port", lambda: 18555)
    respx.get("http://127.0.0.1:18555/health").respond(json={"status": "ok"})
    return client.app.state.llama


def test_engine_settings_default_to_lm_studio_or_ollama(client):
    values = client.get("/api/settings").json()["values"]
    assert (values["myai.engine"], values["myai.engine_device"], values["myai.engine_context"]) == (
        "provider",
        "gpu",
        4096,
    )
    assert client.patch("/api/settings", json={"myai.engine": "cloud"}).json()["error"]["code"] == "INVALID_SETTING"
    assert client.patch("/api/settings", json={"myai.engine_context": 1000}).status_code == 400


def test_server_listens_on_this_pc_only_with_a_key_and_no_web_page(tmp_path):
    args = llama_server.server_args(tmp_path / "llama-server.exe", tmp_path / "m.gguf", "m", 5000, "cpu", 4096)
    assert args[args.index("--host") + 1] == "127.0.0.1" and "--api-key" not in args  # others can read the line
    assert llama_server.server_env("k")["LLAMA_API_KEY"] == "k"
    assert args[args.index("-ngl") + 1] == "0" and "--no-webui" in args and "--jinja" in args
    assert args[args.index("--repeat-penalty") + 1] == "1.1"  # off by default: small models loop
    gpu = llama_server.server_args(tmp_path / "x.exe", tmp_path / "m.gguf", "m", 5000, "gpu", 8192)
    assert gpu[gpu.index("-ngl") + 1] == "999" and gpu[gpu.index("-c") + 1] == "8192"


def test_zip_names_that_leave_the_folder_are_refused(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.exe", b"x")
    with pytest.raises(AppError) as e:
        llama_server.safe_extract(bad, tmp_path / "out")
    assert e.value.params["reason"] == "unsafe_name" and not (tmp_path / "evil.exe").exists()


@respx.mock
async def test_a_download_with_the_wrong_checksum_is_not_kept(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("llama-server.exe", b"MZ")
    respx.get(llama_server.ENGINE["url"]).respond(content=buf.getvalue())
    engine = llama_server.LlamaEngine(tmp_path)
    engine.start_download()
    await engine.wait()
    assert engine.progress["state"] == "failed" and engine.progress["error"]["params"]["reason"] == "checksum"
    assert not llama_server.installed(tmp_path) and not list((tmp_path / "llama" / "engine").glob("*.zip*"))


async def test_the_server_needs_the_program_and_the_file(tmp_path):
    engine = llama_server.LlamaEngine(tmp_path)
    with pytest.raises(AppError) as e:
        await engine.ensure(tmp_path / "m.gguf", "m", "gpu", 4096)
    assert e.value.code == "LLAMA_NOT_INSTALLED"
    exe = llama_server.engine_dir(tmp_path) / "llama-server.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"MZ")
    with pytest.raises(AppError) as e:
        await engine.ensure(tmp_path / "missing.gguf", "m", "gpu", 4096)
    assert e.value.code == "MYAI_FILE_MISSING"


@respx.mock
async def test_one_server_is_reused_restarted_for_another_model_and_stopped_when_idle(client, fake_server, tmp_path):
    a, b = tmp_path / "a.gguf", tmp_path / "b.gguf"
    a.write_bytes(b"GGUF")
    b.write_bytes(b"GGUF")
    url, key = await fake_server.ensure(a, "a", "gpu", 4096)
    assert url == "http://127.0.0.1:18555" and len(key) >= 24
    assert FakeProc.started[0].env["LLAMA_API_KEY"] == key and key not in FakeProc.started[0].args
    assert (await fake_server.ensure(a, "a", "gpu", 4096))[1] == key and len(FakeProc.started) == 1
    _, key_b = await fake_server.ensure(b, "b", "gpu", 4096)
    assert len(FakeProc.started) == 2 and FakeProc.started[0].killed and key_b != key  # a new key each start
    assert fake_server.status()["model"] == "b"
    assert not fake_server.unload_if_idle(idle_seconds=60)
    assert fake_server.unload_if_idle(idle_seconds=0) and FakeProc.started[1].killed
    assert fake_server.status()["running"] is False


@respx.mock
def test_a_chat_with_my_ai_answers_through_the_built_in_engine(client, fake_server):
    ai = _create(client)
    record = _export(ai)
    respx.get("http://localhost:1234/api/v1/models").respond(status_code=503)  # LM Studio not running
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})  # nor in Ollama
    # LM Studio / Ollama mode: the AI cannot be used without them
    assert client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"}).json()["error"]["code"] == (
        "AI_DEPLOY_MISSING"
    )
    client.patch("/api/settings", json={"myai.engine": "builtin", "myai.engine_device": "cpu"})
    assert client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"}).json()["trained"] is True
    chat = client.post("/api/chats").json()["id"]
    used = client.patch(f"/api/chats/{chat}", json={"ai_id": ai["id"]}).json()
    stem = record["file"].removesuffix(".gguf")
    assert (used["provider"], used["model"]) == (None, stem)

    route = respx.post("http://127.0.0.1:18555/v1/chat/completions").mock(
        return_value=httpx.Response(200, text=SSE, headers={"content-type": "text/event-stream"})
    )
    respx.post("http://127.0.0.1:18555/v1/chat/completions").mock(return_value=httpx.Response(200, text=SSE))
    text = client.post(f"/api/chats/{chat}/messages", json={"content": "Hello"}).text
    assert "Sabaidee" in text
    sent = route.calls[-1].request
    assert sent.headers["authorization"].startswith("Bearer ") and json.loads(sent.content)["model"] == stem
    assert json.loads(sent.content)["max_tokens"] == 1024  # a My AI chat without its own limit
    answer = client.get(f"/api/chats/{chat}").json()["messages"][-1]
    assert (answer["provider"], answer["content"]) == ("llamacpp", "Sabaidee")
    args = FakeProc.started[0].args
    assert args[args.index("-m") + 1].endswith(record["file"]) and args[args.index("-ngl") + 1] == "0"

    # back to LM Studio / Ollama mode: the chat cannot answer until the AI is there
    client.patch("/api/settings", json={"myai.engine": "provider"})
    r = client.post(f"/api/chats/{chat}/messages", json={"content": "Hello"})
    assert r.json()["error"]["code"] == "NO_MODEL_SELECTED"


def test_settings_my_ai_routes_are_pc_only_and_report_status(client):
    s = client.get("/api/llama/status").json()
    assert s["installed"] is False and s["running"] is False and s["version"] == llama_server.ENGINE["tag"]
    assert client.post("/api/llama/stop").json()["running"] is False


def test_neighbouring_messages_of_one_role_are_joined_for_strict_chat_templates():
    from app.providers.llamacpp import alternate_roles

    sent = alternate_roles(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Example question"},
            {"role": "user", "content": "Real question"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "content": "result"},
            {"role": "assistant", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "system", "content": "Later rule."},
        ]
    )
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "assistant"]
    assert sent[0]["content"].endswith("Later rule.")
    assert sent[1]["content"] == "Example question\n\nReal question" and sent[4]["content"] == "a\n\nb"


@respx.mock
async def test_a_template_that_cannot_take_tools_answers_without_them(client, fake_server, tmp_path):
    from app.providers.base import ChatParams
    from app.providers.llamacpp import LlamaCppProvider

    gguf = tmp_path / "eco.gguf"
    gguf.write_bytes(b"GGUF")
    refused = '{"error":{"code":400,"message":"Unable to generate parser for this template."}}'
    route = respx.post("http://127.0.0.1:18555/v1/chat/completions").mock(
        side_effect=[httpx.Response(400, text=refused), httpx.Response(200, text=SSE)]
    )
    provider = LlamaCppProvider(fake_server, gguf, "eco", "gpu", 4096)
    assert await provider.supports_tools("eco") is True  # not known yet
    tools = [{"type": "function", "function": {"name": "list_dir", "parameters": {"type": "object"}}}]
    events = [ev async for ev in provider.stream_chat("eco", [{"role": "user", "content": "hi"}], ChatParams(), tools)]
    assert "".join(ev.text or "" for ev in events) == "Sabaidee"
    first, retry = (json.loads(c.request.content) for c in route.calls)
    assert "tools" in first and "tools" not in retry
    assert await provider.supports_tools("eco") is False  # Agent mode answers without tools from now on


@respx.mock
def test_compare_and_evaluate_can_use_a_my_ai_file_on_the_built_in_engine(client, fake_server):
    import time

    ai = _create(client)
    record = _export(ai)
    stem = record["file"].removesuffix(".gguf")
    respx.get("http://localhost:1234/api/v1/models").respond(status_code=503)
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    client.patch("/api/settings", json={"myai.engine": "builtin"})
    assert client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"}).json()["trained"] is True
    models = client.get("/api/llama/models").json()
    assert [(m["name"], m["ai_id"]) for m in models] == [(stem, ai["id"])]
    respx.post("http://127.0.0.1:18555/v1/chat/completions").mock(return_value=httpx.Response(200, text=SSE))

    # Evaluate: the run answers through the engine
    eval_set = client.post("/api/evals/sets", json={"name": "Lao", "items": [{"prompt": "Hello"}]}).json()
    run = client.post(
        "/api/evals/runs", json={"set_id": eval_set["id"], "targets": [{"provider": "llamacpp", "model": stem}]}
    ).json()
    for _ in range(100):
        got = client.get(f"/api/evals/runs/{run['id']}").json()
        if got["status"] != "running":
            break
        time.sleep(0.05)
    assert got["status"] == "done" and got["results"][0]["output"] == "Sabaidee"
    assert got["results"][0]["provider"] == "llamacpp"

    # Compare: a column on the engine (Compare takes two or three)
    targets = [{"provider": "llamacpp", "model": stem}, {"provider": "llamacpp", "model": stem}]
    cmp = client.post("/api/compare", json={"prompt": "Hello", "targets": targets}).json()
    text = client.post(f"/api/compare/{cmp['id']}/run", json={"index": 0}).text
    assert "Sabaidee" in text
    # an unknown file is refused clearly
    run = client.post(
        "/api/evals/runs", json={"set_id": eval_set["id"], "targets": [{"provider": "llamacpp", "model": "nope"}]}
    ).json()
    for _ in range(100):
        got = client.get(f"/api/evals/runs/{run['id']}").json()
        if got["status"] != "running":
            break
        time.sleep(0.05)
    assert got["results"][0]["error_code"] == "MODEL_NOT_FOUND"


@respx.mock
def test_the_forgetting_check_can_run_on_the_built_in_engine(client, monkeypatch):
    ai = _create(client)
    _export(ai)
    respx.get("http://localhost:1234/api/v1/models").respond(status_code=503)
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    client.patch("/api/settings", json={"myai.engine": "builtin"})
    assert client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"}).json()["trained"] is True
    started = []
    monkeypatch.setattr(client.app.state.evals, "start", started.append)
    name = client.get("/api/llama/models").json()[0]["name"]
    body = {"provider": "llamacpp", "model": name}
    out = client.post(f"/api/myai/{ai['id']}/runs/run-001/forgetting", json=body).json()
    # the trained run runs in the app too (its GGUF by file name), and so can what it is compared with
    assert out["targets"] == [body, {"provider": "llamacpp", "model": name}] and started == [out["eval_run_id"]]


@respx.mock
def test_a_quick_test_asks_five_questions_and_flags_loops(client, monkeypatch):
    from app.providers.base import ChatEvent, Provider
    from app.services import myai as myai_service

    class Looping(Provider):
        name = "fake"

        def __init__(self):
            super().__init__("http://localhost:1")
            self.asked = []

        async def stream_chat(self, model, messages, params):
            self.asked.append(messages[-1]["content"])
            if "ລາວ" in messages[-1]["content"]:
                for _ in range(100):
                    yield ChatEvent(text="ສະບາຍດີ! ມື້ນີ້ ດີ!}{")  # never ends
            else:
                yield ChatEvent(text="ຄຳຕອບ")
            yield ChatEvent(done=True)

    fake = Looping()
    ai = _create(client)
    _export(ai)
    respx.get("http://localhost:1234/api/v1/models").respond(status_code=503)
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    client.patch("/api/settings", json={"myai.engine": "builtin"})
    client.post(f"/api/myai/{ai['id']}/register", json={"run": "run-001"})
    monkeypatch.setattr(myai_service, "builtin_by_name", lambda session, engine, name: fake)
    from pathlib import Path

    (Path(ai["folder"]) / "training" / "run-001").mkdir(parents=True, exist_ok=True)
    out = client.post(f"/api/myai/{ai['id']}/runs/run-001/quick-test").json()
    assert len(out["answers"]) == 5 and out["target"]["provider"] == "llamacpp"
    assert out["repeating"] == 1 and out["good"] == 4 and out["lao"] == 5
    looped = next(a for a in out["answers"] if "repeating" in a["problems"])
    assert looped["answer"] == "ສະບາຍດີ! ມື້ນີ້ ດີ!}{"  # cut back to one copy
    runs = client.get(f"/api/myai/{ai['id']}/runs").json()
    assert runs[0]["quick_test"]["good"] == 4 and runs[0]["quick_test"]["total"] == 5
    # the AI itself carries the quick test of the version chats use (a warning before choosing it)
    assert client.get("/api/myai").json()["items"][0]["quick_test"]["good"] == 4


async def test_quick_test_flags_another_language_and_made_up_words():
    from app.providers.base import ChatEvent, Provider
    from app.services import quick_test

    class Says(Provider):
        name = "fake"

        def __init__(self, text):
            super().__init__("http://localhost:1")
            self.text = text

        async def stream_chat(self, model, messages, params):
            yield ChatEvent(text=self.text)
            yield ChatEvent(done=True)

    ask = lambda text, q="ສະບາຍດີ": quick_test.answer(Says(text), "m", "", q)  # noqa: E731
    assert (await ask("ສະບາຍດີ! ມີຫຍັງໃຫ້ຊ່ວຍບໍ່"))["problems"] == []
    assert (await ask("สวัสดีครับ"))["problems"] == ["wrong_language"]
    assert (await ask("Hello, who are you?"))["problems"] == ["wrong_language"]
    assert (await ask("ຂ້າພະເຈົ້າເປັນຜູ້ຊ່ວຍ Educación ແລະ Autónoma ສຳລັບທຸກຄົນ"))["problems"] == ["mixed"]
    assert (await ask("ຮັກສາ 保存 ສຸຂະພາບ"))["problems"] == ["mixed"]
    # asked in Thai: an answer in Thai with English terms is fine
    assert (await ask("ใช้การเรียนรู้เชิงลึก (Deep Learning)", q="ทำไม AI จึงเก่ง"))["problems"] == []


def test_every_run_is_quick_tested_on_the_same_questions_and_compared(client, monkeypatch):
    import json
    from pathlib import Path

    from app.providers.base import ChatEvent, Provider
    from app.services import myai as myai_service

    class Answers(Provider):
        name = "fake"
        text = "ຄຳຕອບ"

        def __init__(self):
            super().__init__("http://localhost:1")

        async def stream_chat(self, model, messages, params):
            yield ChatEvent(text=self.text)
            yield ChatEvent(done=True)

    fake = Answers()
    ai = _create(client)
    folder = Path(ai["folder"])
    datasets = folder / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)

    def split(name, questions):
        rows = [
            {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": "ok"}]} for q in questions
        ]
        (datasets / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    split("test.jsonl", ["ຄຳຖາມ 1", "ຄຳຖາມ 2"])
    respx.get("http://localhost:1234/api/v1/models").respond(status_code=503)
    respx.get("http://localhost:11434/api/tags").respond(json={"models": []})
    client.patch("/api/settings", json={"myai.engine": "builtin"})
    monkeypatch.setattr(myai_service, "builtin_by_name", lambda session, engine, name: fake)
    for run in ("run-001", "run-002"):
        _export(ai, run, content=f"GGUF {run}".encode())
        client.post(f"/api/myai/{ai['id']}/register", json={"run": run})
        (folder / "training" / run).mkdir(parents=True, exist_ok=True)
    first = client.post(f"/api/myai/{ai['id']}/runs/run-001/quick-test").json()
    asked = client.get(f"/api/myai/{ai['id']}/quick-questions").json()["questions"]
    assert asked[:2] == ["ຄຳຖາມ 1", "ຄຳຖາມ 2"] and len(asked) == 5
    assert first["answers"][0]["reference"] == "ok"

    # a new split: the kept questions are asked again, and one is now in the training part
    split("test.jsonl", ["ຄຳຖາມ 9"])
    split("train.jsonl", ["ຄຳຖາມ 1"])
    fake.text = "Hello"  # not Lao any more: a problem in every answer
    second = client.post(f"/api/myai/{ai['id']}/runs/run-002/quick-test").json()
    assert [a["question"] for a in second["answers"]] == asked and second["trained_on"] == 1
    runs = {r["run"]: r for r in client.get(f"/api/myai/{ai['id']}/runs").json()}
    assert runs["run-002"]["quick_test"]["change"] == {"vs": "run-001", "good": -5, "lao": -5}
    assert "change" not in runs["run-001"]["quick_test"]

    assert client.delete(f"/api/myai/{ai['id']}/quick-questions").json() == {"questions": []}
    assert client.get(f"/api/myai/{ai['id']}/quick-questions").json() == {"questions": []}
