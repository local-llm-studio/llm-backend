import respx

from tests.test_chats_streaming import mock_ollama_reply, new_chat, parse_sse


def ask(client, chat_id, text):
    return parse_sse(client.post(f"/api/chats/{chat_id}/messages", json={"content": text}).text)


@respx.mock
def test_branch_copies_the_path_up_to_a_message(client):
    mock_ollama_reply("answer")
    chat = new_chat(client)
    client.patch(f"/api/chats/{chat['id']}", json={"system_prompt": "Be brief.", "params": {"temperature": 0.3}})
    ask(client, chat["id"], "one")
    ask(client, chat["id"], "two")
    original = client.get(f"/api/chats/{chat['id']}").json()
    first_answer = original["messages"][1]
    client.put(f"/api/messages/{first_answer['id']}/rating", json={"rating": 1})

    branch = client.post(f"/api/messages/{first_answer['id']}/branch").json()
    assert branch["id"] != chat["id"]
    assert (branch["parent_chat_id"], branch["branched_from_message_id"]) == (chat["id"], first_answer["id"])
    assert branch["parent_chat_title"] == original["title"]
    assert (branch["system_prompt"], branch["params"], branch["model"]) == ("Be brief.", {"temperature": 0.3}, "a:1b")
    assert [(m["role"], m["content"]) for m in branch["messages"]] == [("user", "one"), ("assistant", "answer")]
    assert branch["messages"][1]["rating"] == 1
    assert {m["id"] for m in branch["messages"]}.isdisjoint({m["id"] for m in original["messages"]})
    assert branch["messages"][1]["parent_id"] == branch["messages"][0]["id"]

    # The branch continues on its own; the original is unchanged.
    ask(client, branch["id"], "three")
    assert len(client.get(f"/api/chats/{branch['id']}").json()["messages"]) == 4
    assert len(client.get(f"/api/chats/{chat['id']}").json()["messages"]) == 4

    # Deleting the original keeps the branch.
    client.delete(f"/api/chats/{chat['id']}")
    kept = client.get(f"/api/chats/{branch['id']}").json()
    assert kept["parent_chat_id"] is None and len(kept["messages"]) == 4


def test_branch_unknown_message(client):
    assert client.post("/api/messages/nope/branch").status_code == 404
