import json

import respx

from tests.test_chats_streaming import OLLAMA, parse_sse

LMS = "http://localhost:1234"


def mock_lmstudio(text):
    chunk = {"choices": [{"delta": {"content": text}}]}
    usage = {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
    body = f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(usage)}\n\ndata: [DONE]\n\n"
    return respx.post(f"{LMS}/v1/chat/completions").respond(text=body)


def ndjson_reply(text):
    lines = [json.dumps({"message": {"content": text}, "done": False}), json.dumps({"done": True, "eval_count": 2})]
    return "\n".join(lines) + "\n"


@respx.mock
def test_compare_runs_each_model_and_stays_out_of_chats(client):
    respx.post(f"{OLLAMA}/api/chat").respond(text=ndjson_reply("from ollama"))
    lms = mock_lmstudio("from lm studio")
    body = {
        "prompt": "What is a context window?",
        "system_prompt": "Be brief.",
        "targets": [{"provider": "ollama", "model": "a:1b"}, {"provider": "lmstudio", "model": "google/gemma"}],
    }
    run = client.post("/api/compare", json=body).json()
    assert run["prompt"] == "What is a context window?" and run["answers"] == []
    assert run["targets"][1] == {"provider": "lmstudio", "model": "google/gemma"}

    for i in (0, 1):
        events = parse_sse(client.post(f"/api/compare/{run['id']}/run", json={"index": i}).text)
        assert events[-1][0] == "done"
    sent = json.loads(lms.calls[0].request.content)
    assert sent["model"] == "google/gemma" and sent["messages"][0] == {"role": "system", "content": "Be brief."}

    detail = client.get(f"/api/compare/{run['id']}").json()
    assert [(a["provider"], a["model"], a["content"]) for a in detail["answers"]] == [
        ("ollama", "a:1b", "from ollama"),
        ("lmstudio", "google/gemma", "from lm studio"),
    ]
    assert [c["id"] for c in client.get("/api/compare").json()] == [run["id"]]
    assert client.get("/api/chats").json() == []
    assert client.get("/api/search", params={"q": "context window"}).json() == []

    # Continue one answer as a normal chat, with that answer's model.
    chat = client.post(f"/api/messages/{detail['answers'][1]['id']}/branch").json()
    assert (chat["kind"], chat["provider"], chat["model"]) == ("chat", "lmstudio", "google/gemma")
    assert chat["params"] == {} and chat["use_corrections"] is True
    assert [m["content"] for m in chat["messages"]] == ["What is a context window?", "from lm studio"]
    assert [c["id"] for c in client.get("/api/chats").json()] == [chat["id"]]


def test_compare_validation(client):
    one = {"prompt": "x", "targets": [{"provider": "ollama", "model": "a"}]}
    assert client.post("/api/compare", json=one).status_code == 422
    bad = {"prompt": "x", "targets": [{"provider": "ollama", "model": "a"}, {"provider": "nope", "model": "b"}]}
    assert client.post("/api/compare", json=bad).json()["error"]["code"] == "UNKNOWN_PROVIDER"
    ok = {"prompt": "x", "targets": [{"provider": "ollama", "model": "a"}, {"provider": "ollama", "model": "b"}]}
    run = client.post("/api/compare", json=ok).json()
    assert client.post(f"/api/compare/{run['id']}/run", json={"index": 2}).json()["error"]["code"] == "INVALID_PARAM"
    chat = client.post("/api/chats").json()
    assert client.get(f"/api/compare/{chat['id']}").status_code == 404
