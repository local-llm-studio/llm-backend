import json

import httpx
import respx

from app.services.summaries import clean_title
from tests.test_chats_streaming import OLLAMA, new_chat, parse_sse


def ollama_text(text, prompt_tokens=None):
    done = {"done": True, "eval_count": 3}
    if prompt_tokens:
        done["prompt_eval_count"] = prompt_tokens
    lines = [json.dumps({"message": {"content": text}, "done": False}), json.dumps(done)]
    return httpx.Response(200, text="\n".join(lines) + "\n")


def test_clean_title():
    assert clean_title('Title: "Capital of Laos."\nextra') == "Capital of Laos"
    assert clean_title("**ນະຄອນຫຼວງຂອງລາວ**") == "ນະຄອນຫຼວງຂອງລາວ"
    assert clean_title("\n\n") == ""
    assert len(clean_title("x" * 300)) == 80


@respx.mock
def test_first_reply_gets_a_model_title(client):
    client.patch("/api/settings", json={"chat.auto_title": True})
    respx.post(f"{OLLAMA}/api/show").mock(return_value=httpx.Response(200, json={}))  # helper calls ask think off
    route = respx.post(f"{OLLAMA}/api/chat").mock(
        side_effect=[ollama_text("Vientiane."), ollama_text("<think>hmm</think>Capital of Laos"), ollama_text("ok")]
    )
    chat = new_chat(client)
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "capital of laos?"}).text)
    assert [e for e, _ in events][-2:] == ["done", "title"]
    assert events[-1][1] == {"title": "Capital of Laos"}
    title_request = json.loads(route.calls[1].request.content)
    assert (
        "title" in title_request["messages"][0]["content"] and "Vientiane." in title_request["messages"][1]["content"]
    )
    assert client.get(f"/api/chats/{chat['id']}").json()["title"] == "Capital of Laos"

    # Only the first reply is titled.
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "and Thailand?"}).text)
    assert [e for e, _ in events][-1] == "done" and route.call_count == 3


@respx.mock
def test_renamed_chat_keeps_its_name(client):
    client.patch("/api/settings", json={"chat.auto_title": True})
    respx.post(f"{OLLAMA}/api/chat").mock(side_effect=[ollama_text("answer"), ollama_text("Model title")])
    chat = new_chat(client)
    client.patch(f"/api/chats/{chat['id']}", json={"title": "My name"})
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "q"}).text)
    assert [e for e, _ in events][-1] == "done"
    assert client.get(f"/api/chats/{chat['id']}").json()["title"] == "My name"


@respx.mock
def test_long_chat_is_summarized_near_the_context_limit(client):
    chat = new_chat(client)
    client.patch(f"/api/chats/{chat['id']}", json={"params": {"num_ctx": 1000}, "system_prompt": "Be brief."})
    respx.post(f"{OLLAMA}/api/show").mock(return_value=httpx.Response(200, json={}))  # helper calls ask think off
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_text("short answer", prompt_tokens=100))
    for i in range(4):  # 8 messages, small token counts: no summary yet
        events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": f"question {i}"}).text)
        assert events[0][0] == "start"
    assert client.get(f"/api/chats/{chat['id']}").json()["summary"] is None

    # This reply used 900 tokens of 1000: the summary is made right after it (while the user
    # reads the answer), so the next question does not wait for it.
    route.mock(
        side_effect=[ollama_text("answer 4", prompt_tokens=900), ollama_text("SUMMARY: the user asked questions 0-2.")]
    )
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "question 4"}).text)
    assert "summarizing" not in [e for e, _ in events]
    summary_request = json.loads(route.calls[-1].request.content)["messages"]
    assert "Summarize" in summary_request[0]["content"] and "question 0" in summary_request[1]["content"]
    assert client.get(f"/api/chats/{chat['id']}").json()["summary"] == "SUMMARY: the user asked questions 0-2."

    route.mock(side_effect=[ollama_text("answer 5")])
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "question 5"}).text)
    assert [e for e, _ in events][0] == "start"
    sent = json.loads(route.calls[-1].request.content)["messages"]
    assert sent[0]["role"] == "system" and sent[0]["content"].startswith("Be brief.")
    assert "SUMMARY: the user asked questions 0-2." in sent[0]["content"]
    contents = [m["content"] for m in sent[1:]]
    assert "question 0" not in contents and contents[-1] == "question 5"
    assert len(sent) == 1 + 7  # system + the 6 kept after the summary + the new question

    detail = client.get(f"/api/chats/{chat['id']}").json()
    assert detail["summary"] == "SUMMARY: the user asked questions 0-2."
    assert detail["summary_upto_id"] in [m["id"] for m in detail["messages"]]


@respx.mock
def test_summary_is_skipped_when_the_limit_is_unknown_or_switched_off(client):
    chat = new_chat(client)  # Ollama without num_ctx: limit unknown
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_text("a", prompt_tokens=100_000))
    for i in range(5):
        parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": f"q{i}"}).text)
    assert route.call_count == 5

    client.patch(f"/api/chats/{chat['id']}", json={"params": {"num_ctx": 1000}})
    client.patch("/api/settings", json={"chat.auto_summarize": False})
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "q5"}).text)
    assert events[0][0] == "start" and route.call_count == 6


@respx.mock
def test_manual_summarize(client):
    chat = new_chat(client)
    respx.post(f"{OLLAMA}/api/show").mock(return_value=httpx.Response(200, json={}))  # helper calls ask think off
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_text("a"))
    r = client.post(f"/api/chats/{chat['id']}/summarize").json()
    assert r["error"]["code"] == "NOTHING_TO_SUMMARIZE"
    for i in range(4):
        parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": f"q{i}"}).text)
    route.mock(return_value=ollama_text("the summary"))
    detail = client.post(f"/api/chats/{chat['id']}/summarize").json()
    assert detail["summary"] == "the summary"
    assert detail["summary_upto_id"] == detail["messages"][1]["id"]  # 8 messages, newest 6 kept
    again = client.post(f"/api/chats/{chat['id']}/summarize").json()
    assert again["error"]["code"] == "NOTHING_TO_SUMMARIZE"

    route.mock(return_value=ollama_text(""))
    parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "q4"}).text)
    assert client.post(f"/api/chats/{chat['id']}/summarize").json()["error"]["code"] == "SUMMARY_FAILED"


@respx.mock
def test_summary_on_another_branch_is_not_used(client):
    chat = new_chat(client)
    respx.post(f"{OLLAMA}/api/show").mock(return_value=httpx.Response(200, json={}))  # helper calls ask think off
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_text("a"))
    for i in range(4):
        parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": f"q{i}"}).text)
    route.mock(return_value=ollama_text("old branch summary"))
    detail = client.post(f"/api/chats/{chat['id']}/summarize").json()
    first_question = detail["messages"][0]
    # Edit the first question: the new branch does not contain the summarized messages.
    route.mock(return_value=ollama_text("b"))
    parse_sse(client.post(f"/api/messages/{first_question['id']}/edit", json={"content": "new q0"}).text)
    sent = json.loads(route.calls[-1].request.content)["messages"]
    assert sent == [{"role": "user", "content": "new q0"}]


@respx.mock
def test_a_summary_is_still_made_first_when_the_request_would_not_fit(client):
    # the summary after the answer failed: the next question makes it before answering
    respx.post(f"{OLLAMA}/api/show").mock(return_value=httpx.Response(200, json={}))
    chat = new_chat(client)
    client.patch(f"/api/chats/{chat['id']}", json={"params": {"num_ctx": 1000}})
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_text("short answer", prompt_tokens=100))
    for i in range(4):
        parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": f"question {i}"}).text)
    route.mock(side_effect=[ollama_text("answer 4", prompt_tokens=990), httpx.Response(500, text="busy")])
    parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "question 4"}).text)
    assert client.get(f"/api/chats/{chat['id']}").json()["summary"] is None
    route.mock(side_effect=[ollama_text("SUMMARY: earlier."), ollama_text("answer 5")])
    events = parse_sse(client.post(f"/api/chats/{chat['id']}/messages", json={"content": "question 5"}).text)
    assert [e for e, _ in events][:2] == ["summarizing", "start"]


def test_helper_calls_ask_the_model_not_to_think():
    import asyncio

    from app.providers.base import ChatEvent, Provider

    seen = []

    class Fake(Provider):
        name = "ollama"

        async def stream_chat(self, model, messages, params, tools=None):
            seen.append(params.think)
            yield ChatEvent(text="<think>x</think>ok")
            yield ChatEvent(done=True)

    fake = Fake("http://localhost:11434")
    assert asyncio.run(fake.complete("m", [], 10, think="off")) == "ok"
    assert asyncio.run(fake.complete("m", [], 10)) == "ok"
    assert seen == ["off", None]  # evaluations, teacher data and canvas keep the model's own way
