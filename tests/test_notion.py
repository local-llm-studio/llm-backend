"""The Notion connector (PHASE12.md item 100; threat model T-16)."""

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
