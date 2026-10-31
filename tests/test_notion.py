"""The Notion connector (threat model T-16)."""

import json

import httpx
import pytest
import respx

from app.agent import config as agent_config
from app.agent import notion, policy
from app.agent.tools import REGISTRY, ToolContext, available
from app.errors import AppError

TOKEN = "ntn_" + "a" * 40
PAGE = "1234567890abcdef1234567890abcdef"
PAGE_ID = "12345678-90ab-cdef-1234-567890abcdef"


def ctx() -> ToolContext:
    return ToolContext(agent_config.AgentConfig(enabled=True, notion_token=TOKEN), [], "c", {})


def test_tools_need_the_token_and_writes_always_ask():
    assert not {"notion_search", "notion_create_page"} & set(available(agent_config.AgentConfig(enabled=True)))
    assert {"notion_search", "notion_read_page", "notion_create_page", "notion_append"} <= set(available(ctx().config))
    assert REGISTRY["notion_search"].tier == "T1" and REGISTRY["notion_search"].taints is True
    assert REGISTRY["notion_create_page"].tier == "T3" and REGISTRY["notion_append"].tier == "T3"
    auto = policy.Grants(auto=True)
    assert policy.decide(REGISTRY["notion_append"], {}, ctx().config, auto, policy.Turn()) == policy.ASK
    assert policy.decide(REGISTRY["notion_search"], {}, ctx().config, auto, policy.Turn(tainted=True)) == policy.ASK


def test_ids_come_from_ids_or_links_and_nothing_else():
    assert notion.page_id(PAGE) == PAGE_ID
    assert notion.page_id(f"https://www.notion.so/My-Plan-{PAGE}?pvs=4") == PAGE_ID
    with pytest.raises(AppError) as e:
        notion.page_id("../../users")
    assert e.value.code == "NOTION_BAD_ID"


def test_markdown_becomes_blocks_with_long_text_split():
    blocks = notion.markdown_blocks("# Plan\n- rice\n2. water\n- [x] done\n```py\nx = 1\n```\n" + "z" * 2500)
    kinds = [b["type"] for b in blocks]
    assert kinds == ["heading_1", "bulleted_list_item", "numbered_list_item", "to_do", "code", "paragraph"]
    assert blocks[3]["to_do"]["checked"] is True and blocks[4]["code"]["language"] == "py"
    assert [len(t["text"]["content"]) for t in blocks[5]["paragraph"]["rich_text"]] == [2000, 500]


@respx.mock
async def test_search_and_read_send_the_token_and_the_version():
    search = respx.post(f"{notion.API}/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "object": "page",
                        "id": PAGE_ID,
                        "url": "https://www.notion.so/x",
                        "properties": {"Name": {"type": "title", "title": [{"plain_text": "Rice plan"}]}},
                    }
                ]
            },
        )
    )
    out = await REGISTRY["notion_search"].run({"query": "rice"}, ctx())
    assert "Rice plan (page, id 12345678-" in out
    req = search.calls[0].request
    assert req.headers["Authorization"] == f"Bearer {TOKEN}" and req.headers["Notion-Version"] == notion.VERSION
    respx.get(f"{notion.API}/pages/{PAGE_ID}").mock(
        return_value=httpx.Response(200, json={"properties": {}, "url": "u"})
    )
    respx.get(f"{notion.API}/blocks/{PAGE_ID}/children").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "results": [{"type": "heading_2", "heading_2": {"rich_text": [{"plain_text": "June"}]}}],
                    "has_more": True,
                    "next_cursor": "c2",
                },
            ),
            httpx.Response(
                200,
                json={
                    "results": [{"type": "to_do", "to_do": {"checked": True, "rich_text": [{"plain_text": "plant"}]}}],
                    "has_more": False,
                },
            ),
        ]
    )
    text = await REGISTRY["notion_read_page"].run({"page": PAGE}, ctx())
    assert "## June" in text and "- [x] plant" in text


@respx.mock
async def test_create_under_a_page_and_the_preview_shows_everything_sent():
    respx.get(f"{notion.API}/databases/{PAGE_ID}").mock(return_value=httpx.Response(404, json={}))
    create = respx.post(f"{notion.API}/pages").mock(
        return_value=httpx.Response(200, json={"id": "new", "url": "https://notion.so/new"})
    )
    args = {"parent": PAGE, "title": "Notes", "content": "- one\n- two"}
    preview = REGISTRY["notion_create_page"].preview(args, ctx())
    assert preview == {"service": "Notion", "parent": PAGE_ID, "title": "Notes", "content": "- one\n- two"}
    out = await REGISTRY["notion_create_page"].run(args, ctx())
    sent = json.loads(create.calls[0].request.content)
    assert sent["parent"] == {"page_id": PAGE_ID} and len(sent["children"]) == 2 and "https://notion.so/new" in out


@respx.mock
async def test_errors_are_explained():
    respx.post(f"{notion.API}/search").mock(return_value=httpx.Response(401, json={"message": "bad"}))
    with pytest.raises(AppError) as e:
        await REGISTRY["notion_search"].run({"query": "x"}, ctx())
    assert e.value.params["reason"] == "notion_token"
    respx.get(f"{notion.API}/pages/{PAGE_ID}").mock(return_value=httpx.Response(404, json={}))
    with pytest.raises(AppError) as e:
        await REGISTRY["notion_read_page"].run({"page": PAGE}, ctx())
    assert e.value.params["reason"] == "notion_not_shared"


@respx.mock
def test_the_token_is_checked_masked_and_tested(client):
    assert client.put("/api/agent/settings", json={"notion_token": "hello"}).status_code == 400
    r = client.put("/api/agent/settings", json={"notion_token": TOKEN}).json()
    assert r["settings"]["notion_token"] == "" and r["settings"]["notion_token_set"] is True
    assert TOKEN not in client.get("/api/agent").text
    respx.get(f"{notion.API}/users/me").mock(
        return_value=httpx.Response(200, json={"name": "Studio", "bot": {"workspace_name": "Home"}})
    )
    assert client.post("/api/agent/connectors/notion/test").json() == {"name": "Studio", "workspace": "Home"}


BLOCK = "abcdefabcdefabcdefabcdefabcdef12"
BLOCK_ID = "abcdefab-cdef-abcd-efab-cdefabcdef12"


def test_the_edits_always_ask():
    for name in ("notion_update_block", "notion_rename_page", "notion_update_properties"):
        assert REGISTRY[name].tier == "T3", name
        auto = policy.Grants(auto=True)
        assert policy.decide(REGISTRY[name], {}, ctx().config, auto, policy.Turn()) == policy.ASK


@respx.mock
async def test_a_block_is_edited_after_showing_before_and_after_and_not_if_it_changed():
    old = {"type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "Rice: 10 kg"}]}}
    get = respx.get(f"{notion.API}/blocks/{BLOCK_ID}").mock(return_value=httpx.Response(200, json=old))
    patch = respx.patch(f"{notion.API}/blocks/{BLOCK_ID}").mock(return_value=httpx.Response(200, json={}))
    tool = REGISTRY["notion_update_block"]
    args = {"block": BLOCK, "content": "Rice: 12 kg"}
    preview = await tool.preview(args, ctx())
    assert preview["diff"] == "- Rice: 10 kg\n+ Rice: 12 kg"
    approved = ToolContext(ctx().config, [], "c", preview)
    await tool.run(args, approved)
    sent = json.loads(patch.calls[0].request.content)
    assert sent == {"paragraph": {"rich_text": [{"type": "text", "text": {"content": "Rice: 12 kg"}}]}}
    # someone changed the block after the approval: nothing is sent
    get.mock(
        return_value=httpx.Response(200, json={**old, "paragraph": {"rich_text": [{"plain_text": "Rice: 11 kg"}]}})
    )
    with pytest.raises(AppError) as e:
        await tool.run(args, approved)
    assert e.value.code == "CHANGED_SINCE_APPROVAL" and patch.call_count == 1
    # only text blocks
    get.mock(return_value=httpx.Response(200, json={"type": "image", "image": {}}))
    with pytest.raises(AppError):
        await tool.preview(args, ctx())


@respx.mock
async def test_a_page_is_renamed_and_a_rows_properties_are_set_by_type():
    page = {
        "properties": {
            "Name": {"type": "title", "title": [{"plain_text": "Rice"}]},
            "Status": {"type": "status", "status": {"name": "Todo"}},
            "Due": {"type": "date", "date": {"start": "2026-11-01"}},
            "Done": {"type": "checkbox", "checkbox": False},
            "Owner": {"type": "people", "people": []},
        }
    }
    respx.get(f"{notion.API}/pages/{PAGE_ID}").mock(return_value=httpx.Response(200, json=page))
    patch = respx.patch(f"{notion.API}/pages/{PAGE_ID}").mock(return_value=httpx.Response(200, json={}))
    rename = REGISTRY["notion_rename_page"]
    p = await rename.preview({"page": PAGE, "title": "Sticky rice"}, ctx())
    assert p["diff"] == "- Rice\n+ Sticky rice"
    await rename.run({"page": PAGE, "title": "Sticky rice"}, ToolContext(ctx().config, [], "c", p))
    assert (
        json.loads(patch.calls[0].request.content)["properties"]["Name"]["title"][0]["text"]["content"] == "Sticky rice"
    )

    props = REGISTRY["notion_update_properties"]
    args = {"page": PAGE, "values": [{"name": "Status", "value": "Done"}, {"name": "Due", "value": "2026-11-05"},
                                      {"name": "Done", "value": "yes"}]}  # fmt: skip
    p = await props.preview(args, ctx())
    assert p["diff"] == "- Status: Todo\n- Due: 2026-11-01\n- Done: no\n+ Status: Done\n+ Due: 2026-11-05\n+ Done: yes"
    await props.run(args, ToolContext(ctx().config, [], "c", p))
    assert json.loads(patch.calls[1].request.content)["properties"] == {
        "Status": {"status": {"name": "Done"}},
        "Due": {"date": {"start": "2026-11-05"}},
        "Done": {"checkbox": True},
    }
    # people, a wrong date or an unknown name are refused before anything is asked
    for bad in (
        {"name": "Owner", "value": "me"},
        {"name": "Due", "value": "next week"},
        {"name": "Nope", "value": "x"},
    ):
        with pytest.raises(AppError):
            await props.preview({"page": PAGE, "values": [bad]}, ctx())


@respx.mock
async def test_reading_shows_block_ids_and_properties_to_edit():
    page = {"url": "u", "properties": {"Name": {"type": "title", "title": [{"plain_text": "Rice"}]},
                                       "Status": {"type": "select", "select": {"name": "Open"}}}}  # fmt: skip
    respx.get(f"{notion.API}/pages/{PAGE_ID}").mock(return_value=httpx.Response(200, json=page))
    block = {"id": BLOCK_ID, "type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "10 kg"}]}}
    respx.get(f"{notion.API}/blocks/{PAGE_ID}/children").mock(
        return_value=httpx.Response(200, json={"results": [block], "has_more": False})
    )
    text = await REGISTRY["notion_read_page"].run({"page": PAGE}, ctx())
    assert "- Status: Open" in text and f"10 kg  [block {BLOCK_ID}]" in text


@respx.mock
async def test_a_page_can_be_read_by_its_title():
    # small models pass the name ("myplan"), not an id: the exact title wins over the first hit
    other = {
        "object": "page",
        "id": "11111111-1111-1111-1111-111111111111",
        "properties": {"Name": {"type": "title", "title": [{"plain_text": "myplan old"}]}},
    }
    mine = {
        "object": "page",
        "id": PAGE_ID,
        "properties": {"Name": {"type": "title", "title": [{"plain_text": "MyPlan"}]}},
    }
    search = respx.post(f"{notion.API}/search").mock(return_value=httpx.Response(200, json={"results": [other, mine]}))
    respx.get(f"{notion.API}/pages/{PAGE_ID}").mock(return_value=httpx.Response(200, json=mine))
    respx.get(f"{notion.API}/blocks/{PAGE_ID}/children").mock(
        return_value=httpx.Response(200, json={"results": [], "has_more": False})
    )
    preview = await REGISTRY["notion_read_page"].preview({"page": " myplan "}, ctx())
    assert preview == {"page": PAGE_ID, "title": "MyPlan", "service": "Notion"}
    text = await REGISTRY["notion_read_page"].run({"page": "myplan"}, ctx())
    assert text.startswith("# MyPlan") or "# MyPlan" in text
    assert json.loads(search.calls[0].request.content)["query"] == "myplan"


@respx.mock
async def test_a_title_that_matches_nothing_is_explained():
    respx.post(f"{notion.API}/search").mock(return_value=httpx.Response(200, json={"results": []}))
    with pytest.raises(AppError) as e:
        await REGISTRY["notion_read_page"].run({"page": "nothing here"}, ctx())
    assert e.value.params["reason"] == "notion_not_shared"


def test_the_agent_is_told_to_look_pages_up_by_name():
    from dataclasses import replace

    from app.agent import loop

    say = loop.with_instruction([{"role": "user", "content": "hi"}], ctx().config)[0]["content"]
    assert "never ask the user for a page id" in say
    off = loop.with_instruction([{"role": "user", "content": "hi"}], replace(ctx().config, notion_token=""))
    assert "Notion" not in off[0]["content"]
