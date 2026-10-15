def test_folders_hold_chats_and_deleting_one_keeps_its_chats(client):
    folder = client.post("/api/folders", json={"name": "  Lao   work "}).json()
    assert folder["name"] == "Lao work"  # spaces tidied
    chat = client.post("/api/chats").json()
    moved = client.patch(f"/api/chats/{chat['id']}", json={"folder_id": folder["id"]}).json()
    assert moved["folder_id"] == folder["id"]
    assert client.get("/api/chats").json()[0]["folder_id"] == folder["id"]

    renamed = client.patch(f"/api/folders/{folder['id']}", json={"name": "ງານລາວ"}).json()
    assert renamed["name"] == "ງານລາວ"
    assert [f["name"] for f in client.get("/api/folders").json()] == ["ງານລາວ"]

    assert client.delete(f"/api/folders/{folder['id']}").json() == {"deleted": folder["id"]}
    chats = client.get("/api/chats").json()
    assert [c["id"] for c in chats] == [chat["id"]] and chats[0]["folder_id"] is None
    assert client.get("/api/folders").json() == []


def test_folder_rules(client):
    assert client.post("/api/folders", json={"name": "   "}).status_code == 422
    assert client.post("/api/folders", json={"name": "x" * 81}).status_code == 422
    chat = client.post("/api/chats").json()
    bad = client.patch(f"/api/chats/{chat['id']}", json={"folder_id": "nope"}).json()
    assert bad["error"] == {"code": "FOLDER_NOT_FOUND", "params": {"folder_id": "nope"}}
    assert client.delete("/api/folders/nope").json()["error"]["code"] == "FOLDER_NOT_FOUND"
    # out of a folder again
    folder = client.post("/api/folders", json={"name": "A"}).json()
    client.patch(f"/api/chats/{chat['id']}", json={"folder_id": folder["id"]})
    assert client.patch(f"/api/chats/{chat['id']}", json={"folder_id": None}).json()["folder_id"] is None
