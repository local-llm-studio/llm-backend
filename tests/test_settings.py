def test_chat_panel_setting_is_a_switch(client):
    assert client.get("/api/settings").json()["values"]["ui.chat_panel"] is False  # opened from the model chip
    assert client.patch("/api/settings", json={"ui.chat_panel": True}).json()["values"]["ui.chat_panel"] is True
    bad = client.patch("/api/settings", json={"ui.chat_panel": "no"}).json()
    assert bad["error"] == {"code": "INVALID_SETTING", "params": {"key": "ui.chat_panel"}}


def test_defaults(client):
    values = client.get("/api/settings").json()["values"]
    assert values["ui.language"] == "en"
    assert values["ui.theme"] == "system"
    assert values["storage.save_to_files"] is True


def test_patch_and_persist(client):
    r = client.patch(
        "/api/settings", json={"ui.language": "lo", "providers.ollama.base_url": "http://127.0.0.1:11434/"}
    )
    assert r.status_code == 200
    values = client.get("/api/settings").json()["values"]
    assert values["ui.language"] == "lo"
    assert values["providers.ollama.base_url"] == "http://127.0.0.1:11434"


def test_bad_values_rejected_without_partial_write(client):
    r = client.patch("/api/settings", json={"ui.theme": "dark", "providers.lmstudio.base_url": "http://10.0.0.5:1234"})
    assert r.status_code == 400
    assert r.json()["error"] == {"code": "HOST_NOT_ALLOWED", "params": {"host": "10.0.0.5"}}
    assert client.get("/api/settings").json()["values"]["ui.theme"] == "system"


def test_unknown_key_and_wrong_type(client):
    assert client.patch("/api/settings", json={"nope": 1}).json()["error"]["code"] == "UNKNOWN_SETTING"
    assert client.patch("/api/settings", json={"ui.language": "fr"}).json()["error"]["code"] == "INVALID_SETTING"
    r = client.patch("/api/settings", json={"storage.save_to_files": "yes"})
    assert r.json()["error"]["code"] == "INVALID_SETTING"


def test_ui_mode_and_last_pages(client):
    values = client.get("/api/settings").json()["values"]
    assert (values["ui.mode"], values["ui.page.chat"], values["ui.page.studio"]) == ("chat", "chat", "overview")
    assert client.patch("/api/settings", json={"ui.mode": "studio", "ui.page.studio": "evals"}).status_code == 200
    assert client.get("/api/settings").json()["values"]["ui.page.studio"] == "evals"
    # a page of the other mode, or an unknown mode, is refused
    for bad in ({"ui.page.chat": "evals"}, {"ui.page.studio": "settings"}, {"ui.mode": "lab"}):
        assert client.patch("/api/settings", json=bad).json()["error"]["code"] == "INVALID_SETTING"


def test_every_page_of_the_app_can_be_saved_as_the_last_page():
    """The pages of each mode in the frontend (when it is next to this repository) are all accepted."""
    import re
    from pathlib import Path

    import pytest

    from app.routers.settings import CHOICES

    ui = Path(__file__).resolve().parents[2] / "llm-frontend" / "src" / "stores" / "ui.ts"
    if not ui.is_file():
        pytest.skip("the frontend is not next to this repository")
    text = ui.read_text(encoding="utf-8")
    for name, key in (("CHAT_PAGES", "ui.page.chat"), ("STUDIO_PAGES", "ui.page.studio")):
        listed = re.search(name + r": Page\[\] = \[([^\]]*)\]", text).group(1)
        assert set(re.findall(r'"([a-z]+)"', listed)) == CHOICES[key], key
