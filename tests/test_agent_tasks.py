"""Tasks (threat model T-8): long work in one folder, in the background."""

import asyncio
import json
from pathlib import Path

import pytest
from sqlmodel import Session

from app.agent import config as agent_config
from app.agent import paths
from app.agent import tasks as service
from app.agent.tools import REGISTRY, available
from app.db import get_engine
from app.errors import AppError
from app.models import AgentBenchRun, AgentTask, ChatFolder
from tests.test_agent_core import FakeProvider, call


@pytest.fixture(autouse=True)
def not_admin(monkeypatch):
    from app.agent import admin

    monkeypatch.setattr(admin, "is_elevated", lambda: False)


@pytest.fixture
def setup_task(client, tmp_path, monkeypatch):
    """A root with a work folder, Agent mode on, and the runner talking to a scripted model."""
    root = tmp_path / "root"
    (root / "work").mkdir(parents=True)
    state = client.app.state
    allowed = [f for f in state.agent_protected if not paths.is_within(str(tmp_path), f)]
    runner = state.tasks
    runner._protected = allowed
    with Session(get_engine()) as s:
        agent_config.write(s, {"enabled": True, "roots": [str(root)]}, [], tmp_path / "data", elevated=False)

    def go(rounds, ready=True, **kw):
        provider = FakeProvider(rounds)
        monkeypatch.setattr(service, "get_provider", lambda name, session: provider)
        if ready:
            with Session(get_engine()) as s:
                s.add(AgentBenchRun(provider="ollama", model="m", status="finished", passed=20, total=20))
                s.commit()
        allow = kw.pop("allow_edits", False)
        task_id = runner.create("Make a hello file", str(root / "work"), "ollama", "m", allow, **kw)
        return task_id, provider

    return runner, root / "work", go


async def until(cond, seconds=10.0):
    end = asyncio.get_event_loop().time() + seconds
    while not cond():
        if asyncio.get_event_loop().time() > end:
            raise AssertionError("timed out")
        await asyncio.sleep(0.01)


def task_row(task_id) -> AgentTask:
    with Session(get_engine()) as s:
        return s.get(AgentTask, task_id)


PLAN = {"items": [{"text": "create hello.txt", "status": "doing"}]}


async def test_a_task_plans_asks_for_the_change_and_reports(client, setup_task):
    runner, work, go = setup_task
    task_id, provider = go(
        [call("update_plan", PLAN), call("create_file", {"path": str(work / "hello.txt"), "content": "hi"})]
    )
    await until(lambda: runner.pending)  # the change waits for the user
    [pending] = runner.pending.values()
    assert pending["tool"] == "create_file"
    runner._approvals.approve(pending["id"], pending["args_hash"])
    await runner.wait()
    t = task_row(task_id)
    assert t.status == "done" and t.report == "Finished." and t.steps == 2
    assert json.loads(t.plan_json) == PLAN["items"]
    assert (work / "hello.txt").read_text(encoding="utf-8") == "hi"
    # update_plan was offered in the task, and the task folder was the only root
    assert "update_plan" in {s["function"]["name"] for s in provider.sent[0]["tools"]}
    assert str(work) in provider.sent[0]["messages"][0]["content"]
    # the task's chat is listed nowhere else
    assert client.get("/api/chats").json() == [] and client.get("/api/compare").json() in ([], {"items": []})
    # and its change can be undone
    assert runner.undo_all(Session(get_engine()), task_id)["undone"] == 1
    assert not (work / "hello.txt").exists()


async def test_allow_edits_creates_in_the_task_folder_without_asking(setup_task):
    runner, work, go = setup_task
    task_id, _ = go(
        [call("update_plan", PLAN), call("create_file", {"path": str(work / "a.txt"), "content": "x"}), []],
        allow_edits=True,
    )
    await runner.wait()  # update_plan does not taint, so the grant applies: nothing waited
    assert task_row(task_id).status == "done" and (work / "a.txt").exists()


async def test_the_step_limit_pauses_and_resume_continues_with_the_log(client, setup_task):
    runner, work, go = setup_task
    with Session(get_engine()) as s:
        agent_config.write(s, {"max_task_steps": 1}, [], Path("."), elevated=False)
    task_id, provider = go([call("update_plan", PLAN), call("update_plan", PLAN)])
    await runner.wait()
    t = task_row(task_id)
    assert t.status == "paused" and json.loads(t.error_json)["code"] == "AGENT_STEP_LIMIT"
    with Session(get_engine()) as s:
        agent_config.write(s, {"max_task_steps": 10}, [], Path("."), elevated=False)
    provider.rounds = [[]]  # the model just reports
    runner.resume(task_id)
    await runner.wait()
    assert task_row(task_id).status == "done"
    last = provider.sent[-1]["messages"]
    assert "Continue the task" in last[-1]["content"] and "update_plan" in last[-1]["content"]


async def test_stop_ends_the_task_and_cancels_its_approval(setup_task):
    runner, work, go = setup_task
    task_id, _ = go([call("create_file", {"path": str(work / "b.txt"), "content": "x"})])
    await until(lambda: runner.pending)
    runner.stop(task_id)
    await runner.wait()
    assert task_row(task_id).status == "stopped" and not (work / "b.txt").exists()


def test_rules_before_a_task_starts(setup_task, tmp_path):
    runner, work, go = setup_task
    with pytest.raises(AppError) as e:
        go([[]], ready=False)
    assert e.value.code == "AGENT_MODEL_NOT_READY" and e.value.params["need"] == 80
    with pytest.raises(AppError) as e:
        runner.create("x", str(tmp_path / "elsewhere"), "ollama", "m", False, force=True)
    assert e.value.code in ("PATH_NOT_ALLOWED", "PATH_NOT_FOUND")
    with Session(get_engine()) as s:
        agent_config.write(s, {"enabled": False}, [], Path("."), elevated=False)
    with pytest.raises(AppError) as e:
        runner.create("x", str(work), "ollama", "m", False, force=True)
    assert e.value.code == "AGENT_DISABLED"


def test_update_plan_is_offered_in_tasks_only():
    cfg = agent_config.AgentConfig(enabled=True)
    assert "update_plan" not in available(cfg) and "update_plan" in available(cfg, task=True)
    assert REGISTRY["update_plan"].taints is False and REGISTRY["update_plan"].tier == "T0"


def test_task_limits_are_validated(client):
    with Session(get_engine()) as s:
        for key, bad in (("max_task_steps", 201), ("max_task_minutes", 1), ("ready_percent", 30)):
            with pytest.raises(AppError):
                agent_config.write(s, {key: bad}, [], Path("."), elevated=False)
        cfg = agent_config.write(s, {"max_task_steps": 150, "ready_percent": 90}, [], Path("."), elevated=False)
    assert (cfg.max_task_steps, cfg.ready_percent) == (150, 90)


# --- tasks in a project (T-20c) ---


@pytest.fixture
def project_task(client, tmp_path, monkeypatch, setup_task):
    """A project that links a folder (with a subfolder), outside the Agent settings' folders."""
    runner, _, _ = setup_task
    folder = tmp_path / "farm"
    (folder / "reports").mkdir(parents=True)
    with Session(get_engine()) as s:
        project = ChatFolder(name="Farm", root_path=str(folder))
        s.add(project)
        s.add(AgentBenchRun(provider="ollama", model="m", status="finished", passed=20, total=20))
        s.commit()
        pid = project.id

    def go(rounds, sub="reports"):
        provider = FakeProvider(rounds)
        monkeypatch.setattr(service, "get_provider", lambda name, session: provider)
        return runner.create("Sort the reports", sub, "ollama", "m", False, project_id=pid), provider

    return runner, pid, folder, go


async def test_a_project_task_works_in_the_projects_folder_only(client, project_task):
    runner, pid, folder, go = project_task
    task_id, provider = go([[]])
    await runner.wait()
    t = task_row(task_id)
    assert t.project_id == pid and Path(t.folder) == (folder / "reports").resolve()
    # its folder was the only one given (not the Agent settings' folder)
    assert str((folder / "reports").resolve()) in provider.sent[0]["messages"][0]["content"]
    listed = client.get(f"/api/folders/{pid}/tasks").json()
    assert [x["id"] for x in listed] == [task_id] and listed[0]["project_id"] == pid
    # a folder outside the project's is refused
    with pytest.raises(AppError) as e:
        go([[]], sub=str(folder.parent / "root"))
    assert e.value.code == "PATH_NOT_ALLOWED"


async def test_a_project_task_needs_a_folder_and_rechecks_it_on_resume(client, project_task):
    runner, pid, folder, go = project_task
    bare = client.post("/api/folders", json={"name": "No folder"}).json()
    r = client.post(f"/api/folders/{bare['id']}/tasks", json={"goal": "x", "provider": "ollama", "model": "m"})
    assert r.json()["error"]["code"] == "PROJECT_NO_FOLDER"
    with Session(get_engine()) as s:
        agent_config.write(s, {"max_task_steps": 1}, [], Path("."), elevated=False)
    task_id, _ = go([call("update_plan", PLAN), call("update_plan", PLAN)])
    await runner.wait()
    assert task_row(task_id).status == "paused"
    # the project now links another folder: the task's folder is no longer in it, so it does not run
    other = folder.parent / "other"
    other.mkdir()
    with Session(get_engine()) as s:
        p = s.get(ChatFolder, pid)
        p.root_path = str(other)
        s.add(p)
        s.commit()
    with pytest.raises(AppError) as e:
        runner.resume(task_id)
    assert e.value.code == "PATH_NOT_ALLOWED"


async def test_deleting_a_project_deletes_its_tasks_and_older_tasks_show_in_their_project(client, project_task):
    runner, pid, folder, go = project_task
    task_id, _ = go([[]])
    await runner.wait()
    # an older task (no project) whose folder is in a project's folder is listed there
    with Session(get_engine()) as s:
        agent_config.write(s, {"roots": [str(folder)]}, [], Path("."), elevated=False)
    old_id = runner.create("Older", str(folder / "reports"), "ollama", "m", False, force=True)
    await runner.wait()
    assert {x["id"] for x in client.get(f"/api/folders/{pid}/tasks").json()} == {task_id, old_id}
    assert client.delete(f"/api/folders/{pid}").status_code == 200
    assert task_row(task_id) is None
    assert task_row(old_id) is not None  # not the project's own: it stays
