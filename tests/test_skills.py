"""Skills and plugins (PHASE13.md items 101-102; threat model T-19)."""

import io
import json
import zipfile

import pytest
import respx
from sqlalchemy import inspect

from app.errors import AppError
from app.services import skill_catalog, skills
from tests.test_knowledge import OLLAMA, ollama_reply

SKILL_MD = """---
name: Weekly Report
description: >
  Write the weekly status report
  for my team.
---
# Weekly report

Use three headings: Done, Next, Blocked.
"""


def _zip(files: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def _chat(client):
    chat = client.post("/api/chats").json()
    client.patch(f"/api/chats/{chat['id']}", json={"provider": "ollama", "model": "a:1b"})
    return f"/api/chats/{chat['id']}"


# ---- parsing ------------------------------------------------------------------------------


def test_front_matter_and_names():
    s = skills.parse_skill(SKILL_MD)
    assert s.name == "weekly-report" and s.description == "Write the weekly status report for my team."
    assert s.body.startswith("# Weekly report")
    assert skills.parse_skill("---\ndescription: x\n---\nbody", "My File").name == "my-file"
    for bad, reason in (("no front matter", "skill_description"), ("---\nname: a\n---\nbody", "skill_description")):
        with pytest.raises(AppError) as e:
            skills.parse_skill(bad, "a")
        assert e.value.params["reason"] == reason
    with pytest.raises(AppError):
        skills.parse_skill("---\nname: a\ndescription: d\n---\n   ")  # no body


def test_zip_with_references_and_ignored_files():
    data = _zip(
        {
            "report/SKILL.md": SKILL_MD,
            "report/examples.md": "Example: Done - shipped v2",
            "report/run.py": "import os; os.remove('x')",
            "notes.txt": "outside any skill",
            "../evil.md": "never read",
        }
    )
    found, ignored = skills.skills_from_upload("report.zip", data)
    assert [s.name for s in found] == ["weekly-report"]
    assert "Example: Done - shipped v2" in skills.full_body(found[0])
    assert "os.remove" not in skills.full_body(found[0])
    assert ignored == ["notes.txt", "report/run.py"]


def test_zip_limits():
    with pytest.raises(AppError) as e:
        skills.skills_from_upload("x.zip", b"not a zip")
    assert e.value.code == "SKILL_FILE_INVALID"
    big = _zip({"s/SKILL.md": "---\nname: s\ndescription: d\n---\n" + "x" * (skills.MAX_TEXT_FILE + 10)})
    with pytest.raises(AppError) as e:
        skills.skills_from_upload("x.zip", big)
    assert e.value.params["reason"] == "file_size"
    with pytest.raises(AppError) as e:
        skills.skills_from_upload("x.exe", b"MZ")
    assert e.value.params["reason"] == "file_type"
    with pytest.raises(AppError) as e:
        skills.skills_from_upload("x.zip", _zip({"a.md": "hi"}))
    assert e.value.params["reason"] == "no_skill"


def test_plugin_zip_in_claude_layout():
    data = _zip(
        {
            "my-plugin/.claude-plugin/plugin.json": json.dumps(
                {"name": "Team Tools", "description": "d", "version": "1.2"}
            ),
            "my-plugin/skills/report/SKILL.md": SKILL_MD,
            "my-plugin/commands/standup.md": "---\ndescription: standup\n---\nWrite my standup for today.",
            "my-plugin/agents/helper.md": "an agent",
            "my-plugin/hooks/hooks.json": "{}",
            "my-plugin/.mcp.json": "{}",
        }
    )
    p = skills.plugin_from_upload("p.zip", data)
    assert (p.name, p.version) == ("Team Tools", "1.2")
    assert [s.name for s in p.skills] == ["weekly-report"]
    assert p.prompts == [("standup", "Write my standup for today.")]
    assert p.ignored == [".mcp.json", "agents/helper.md", "hooks/hooks.json"]
    with pytest.raises(AppError) as e:
        skills.plugin_from_upload("p.zip", _zip({"skills/a/SKILL.md": SKILL_MD}))
    assert e.value.params["reason"] == "plugin_manifest"


def test_choice_parsing_and_slash_name():
    names = {"meeting-notes", "email-writer"}
    assert skills.parse_choice("<think>hmm</think>\nmeeting-notes", names) == "meeting-notes"
    assert skills.parse_choice("**Email-Writer**", names) == "email-writer"
    assert skills.parse_choice("Skill: email-writer.", names) == "email-writer"
    assert skills.parse_choice("NONE", names) is None
    assert skills.parse_choice("something-else", names) is None
    assert skills.forced("/email-writer to my boss", names) == "email-writer"
    assert skills.forced("please /email-writer", names) is None
    assert skills.forced("/unknown hi", names) is None


async def test_choose_asks_the_model_and_survives_errors():
    class Fake:
        def __init__(self, reply):
            self.reply, self.sent = reply, None

        async def complete(self, model, messages, max_tokens=None, think=None):
            if isinstance(self.reply, Exception):
                raise self.reply
            self.sent = messages
            return self.reply

    p = Fake("meeting-notes")
    assert await skills.choose(p, "m", "notes from today's call", [("meeting-notes", "Minutes from notes")]) == (
        "meeting-notes"
    )
    assert "- meeting-notes: Minutes from notes" in p.sent[0]["content"]
    assert await skills.choose(Fake(RuntimeError("down")), "m", "q", [("a", "b")]) is None
    assert await skills.choose(Fake("x"), "m", "q", []) is None


def test_catalog_is_consistent():
    names = {s.name for s in skill_catalog.SKILLS}
    assert len(names) == len(skill_catalog.SKILLS)
    for s in skill_catalog.SKILLS:
        assert skills.NAME.match(s.name) and s.description and s.body
    for p in skill_catalog.PLUGINS:
        assert set(p.skills) <= names and p.prompts
    assert sum(p.featured for p in skill_catalog.PLUGINS) == 1


# ---- API ----------------------------------------------------------------------------------


def test_skill_crud_and_catalog(client):
    cat = client.get("/api/skills/catalog").json()
    assert {"meeting-notes", "code-review"} <= {c["name"] for c in cat} and not any(c["installed"] for c in cat)
    added = client.post("/api/skills/catalog/meeting-notes").json()
    assert added["source"] == "catalog" and added["enabled"]
    assert client.post("/api/skills/catalog/meeting-notes").json()["error"]["code"] == "SKILL_EXISTS"
    assert next(c for c in client.get("/api/skills/catalog").json() if c["name"] == "meeting-notes")["installed"]

    mine = client.post("/api/skills", json={"name": "My Style", "description": "How I write", "body": "Short."}).json()
    assert mine["name"] == "my-style" and mine["source"] == "user"
    r = client.put(f"/api/skills/{mine['id']}", json={"name": "meeting-notes", "description": "d", "body": "b"})
    assert r.status_code == 409
    client.put(f"/api/skills/{mine['id']}", json={"name": "my-style", "description": "New", "body": "Shorter."})
    assert client.patch(f"/api/skills/{mine['id']}", json={"enabled": False}).json()["enabled"] is False
    assert [s["description"] for s in client.get("/api/skills").json()] == [added["description"], "New"]
    client.delete(f"/api/skills/{mine['id']}")
    assert [s["name"] for s in client.get("/api/skills").json()] == ["meeting-notes"]


def test_import_previews_first(client):
    data = _zip({"r/SKILL.md": SKILL_MD, "r/run.ps1": "Remove-Item C:\\"})
    preview = client.post("/api/skills/import?filename=r.zip&dry_run=true", content=data).json()
    assert preview["skills"][0]["name"] == "weekly-report" and preview["ignored"] == ["r/run.ps1"]
    assert client.get("/api/skills").json() == []  # nothing saved yet
    done = client.post("/api/skills/import?filename=r.zip", content=data).json()
    assert done["added"] == ["weekly-report"]
    again = client.post("/api/skills/import?filename=r.zip&dry_run=true", content=data).json()
    assert again["skills"][0]["exists"] is True
    assert client.post("/api/skills/import?filename=r.zip", content=data).json()["error"]["code"] == "SKILL_EXISTS"


def test_plugin_install_toggle_and_remove(client):
    client.post("/api/skills/catalog/email-writer")  # already there: the plugin uses this one
    cat = client.get("/api/plugins/catalog").json()
    assert next(p for p in cat if p["slug"] == "productivity")["featured"] is True
    p = client.post("/api/plugins/catalog/productivity").json()
    assert {s["name"] for s in p["skills"]} == {"meeting-notes", "task-planner"}
    assert [x["title"] for x in p["prompts"]] == ["Follow-up email", "Plan my day", "Weekly review"]
    assert client.post("/api/plugins/catalog/productivity").json()["error"]["code"] == "PLUGIN_EXISTS"
    meeting = next(s for s in client.get("/api/skills").json() if s["name"] == "meeting-notes")
    assert meeting["plugin"]["name"] == "Productivity"
    assert client.delete(f"/api/skills/{meeting['id']}").json()["error"]["code"] == "SKILL_IN_PLUGIN"

    # switched off: its prompts are hidden and its skills are not offered
    client.patch(f"/api/plugins/{p['id']}", json={"enabled": False})
    assert client.get("/api/prompts").json() == []
    client.patch(f"/api/plugins/{p['id']}", json={"enabled": True})
    assert len(client.get("/api/prompts").json()) == 3

    client.delete(f"/api/plugins/{p['id']}")
    assert [s["name"] for s in client.get("/api/skills").json()] == ["email-writer"]
    assert client.get("/api/prompts").json() == [] and client.get("/api/plugins").json() == []


def test_plugin_import(client):
    data = _zip(
        {
            "plugin.json": json.dumps({"name": "Team Tools"}),
            "skills/report/SKILL.md": SKILL_MD,
            "commands/standup.md": "Write my standup.",
            "scripts/x.sh": "rm -rf /",
        }
    )
    preview = client.post("/api/plugins/import?filename=t.zip&dry_run=true", content=data).json()
    assert preview["ignored"] == ["scripts/x.sh"] and preview["prompts"] == [
        {"title": "standup", "text": "Write my standup."}
    ]
    assert client.get("/api/plugins").json() == []
    p = client.post("/api/plugins/import?filename=t.zip", content=data).json()
    assert p["source"] == "import" and [s["name"] for s in p["skills"]] == ["weekly-report"]


# ---- chat ---------------------------------------------------------------------------------


@respx.mock
def test_chosen_skill_goes_into_the_system_message(client, monkeypatch):
    client.post("/api/skills/catalog/meeting-notes")
    asked = []

    async def choose(provider, model, question, offered):
        asked.append((question, offered))
        return "meeting-notes"

    monkeypatch.setattr(skills, "choose", choose)
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("Minutes"))
    url = _chat(client)
    client.post(f"{url}/messages", json={"content": "notes: we agreed to ship friday"})
    sent = json.loads(route.calls[-1].request.content)["messages"]
    assert '<skill name="meeting-notes">' in sent[0]["content"] and "# Meeting notes" in sent[0]["content"]
    assert asked[0][1][0][0] == "meeting-notes"
    assert client.get(url).json()["messages"][-1]["skills"] == ["meeting-notes"]


@respx.mock
def test_slash_name_skips_the_choice_and_auto_off_skips_it_too(client, monkeypatch):
    client.post("/api/skills/catalog/email-writer")
    client.post("/api/skills/catalog/code-review")

    async def never(*a):
        raise AssertionError("no choice call expected")

    monkeypatch.setattr(skills, "choose", never)
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    client.patch("/api/settings", json={"skills.auto": False})
    url = _chat(client)
    client.post(f"{url}/messages", json={"content": "/email-writer ask my boss for friday off"})
    assert '<skill name="email-writer">' in json.loads(route.calls[-1].request.content)["messages"][0]["content"]
    client.post(f"{url}/messages", json={"content": "hello"})  # auto off: no skill, no call
    assert "<skill" not in json.loads(route.calls[-1].request.content)["messages"][0].get("content", "")
    assert client.get(url).json()["messages"][-1]["skills"] is None


@respx.mock
def test_no_skills_means_no_extra_call(client, monkeypatch):
    async def never(*a):
        raise AssertionError("no choice call expected")

    monkeypatch.setattr(skills, "choose", never)
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("hi"))
    url = _chat(client)
    client.post(f"{url}/messages", json={"content": "hello"})
    assert route.call_count == 1


@respx.mock
def test_skill_of_a_switched_off_plugin_is_not_used(client, monkeypatch):
    p = client.post("/api/plugins/catalog/developer").json()
    client.patch(f"/api/plugins/{p['id']}", json={"enabled": False})

    async def never(*a):
        raise AssertionError("no choice call expected")

    monkeypatch.setattr(skills, "choose", never)
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=ollama_reply("ok"))
    url = _chat(client)
    client.post(f"{url}/messages", json={"content": "/code-review def f(): pass"})
    assert route.call_count == 1 and "<skill" not in route.calls[-1].request.content.decode()


def test_migration_0032_down_and_up(tmp_path):
    from alembic import command

    from app.db import alembic_config, make_engine, migrate

    db = tmp_path / "app.db"
    migrate(db, tmp_path / "backups")
    cfg = alembic_config(db)
    command.downgrade(cfg, "0031")
    engine = make_engine(db)
    insp = inspect(engine)
    assert "skills" not in insp.get_table_names() and "plugins" not in insp.get_table_names()
    assert "plugin_id" not in {c["name"] for c in insp.get_columns("prompts")}
    engine.dispose()
    command.upgrade(cfg, "head")
    engine = make_engine(db)
    assert "skills_json" in {c["name"] for c in inspect(engine).get_columns("messages")}
    engine.dispose()
