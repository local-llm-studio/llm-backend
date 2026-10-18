"""Agent browser (Phase 14 item 116, threat model T-22)."""

import asyncio
import os
from pathlib import Path

import pytest

from app.agent import browser
from app.agent.config import AgentConfig
from app.agent.tools import REGISTRY, ToolContext
from app.errors import AppError


def test_tiers_are_fixed_and_tools_need_the_switch_and_chromium(tmp_path, monkeypatch):
    assert REGISTRY["browser_open"].tier == "T1"
    assert REGISTRY["browser_read"].tier == "T0"
    assert REGISTRY["browser_click"].tier == "T3" and REGISTRY["browser_type"].tier == "T3"
    browser.configure(tmp_path)  # no Chromium here
    assert not REGISTRY["browser_open"].enabled(AgentConfig(browser=True))
    monkeypatch.setattr(browser, "ready", lambda: True)
    assert REGISTRY["browser_open"].enabled(AgentConfig(browser=True))
    assert not REGISTRY["browser_open"].enabled(AgentConfig())  # off by default


def test_only_public_addresses(monkeypatch):
    async def run(url):
        return await browser.public_url(url)

    for url in ("http://127.0.0.1/", "http://localhost:8765/api/settings", "http://192.168.1.1/", "file:///C:/x",
                "http://router.lan/", "ftp://example.com/"):  # fmt: skip
        assert not asyncio.run(run(url)), url
    assert asyncio.run(run("data:text/html,hi")) and asyncio.run(run("https://93.184.215.14/"))

    # a public-looking name that resolves to this PC (DNS rebinding) is blocked too
    async def fake_getaddrinfo(host, port, type=0):
        return [(2, 1, 6, "", ("127.0.0.1", 0))]

    browser._resolved.clear()
    loop = asyncio.new_event_loop()
    monkeypatch.setattr(loop, "getaddrinfo", fake_getaddrinfo)
    assert not loop.run_until_complete(browser.public_url("https://rebind.example.com/"))
    loop.close()


def test_password_and_payment_fields_are_never_typed_into():
    assert browser.secret_field({"type": "password"})
    assert browser.secret_field({"type": "text", "autocomplete": "cc-number"})
    assert browser.secret_field({"type": "text", "name": "card_number", "text": ""})
    assert browser.secret_field({"type": "text", "name": "", "text": "Security code"})
    assert not browser.secret_field({"type": "search", "name": "q", "text": "Search", "autocomplete": "off"})


def _ctx(chat_id="c1", approved=None):
    return ToolContext(config=AgentConfig(browser=True), protected=[], chat_id=chat_id, approved_preview=approved)


def test_dialog_preview_shows_the_item_text_and_a_screenshot():
    s = browser.Session(context=None, page=None, url="https://example.com/", screenshot="data:image/jpeg;base64,AAA")
    s.items = [
        {"ref": 1, "tag": "a", "type": "", "text": "More", "href": "https://example.com/more", "field": False,
         "name": "", "autocomplete": ""},
        {"ref": 2, "tag": "input", "type": "search", "text": "Search", "href": "", "field": True, "name": "q",
         "autocomplete": ""},
        {"ref": 3, "tag": "input", "type": "password", "text": "Password", "href": "", "field": True, "name": "pw",
         "autocomplete": ""},
    ]  # fmt: skip
    browser.POOL.sessions["c1"] = s
    try:
        click = browser._click_preview({"ref": 1}, _ctx())
        assert click == {"page": "https://example.com/", "item": '[1] a "More" -> https://example.com/more',
                         "screenshot": "data:image/jpeg;base64,AAA"}  # fmt: skip
        typed = browser._type_preview({"ref": 2, "text": "rice prices", "submit": True}, _ctx())
        assert typed["text"] == "rice prices" and typed["submit"] is True
        with pytest.raises(AppError) as e:
            browser._type_preview({"ref": 3, "text": "secret"}, _ctx())
        assert e.value.code == "BROWSER_SECRET_FIELD"
        with pytest.raises(AppError) as e:
            browser._type_preview({"ref": 1, "text": "x"}, _ctx())
        assert e.value.code == "BROWSER_NOT_A_FIELD"
        with pytest.raises(AppError) as e:
            browser._click_preview({"ref": 9}, _ctx())
        assert e.value.code == "BROWSER_UNKNOWN_ITEM"
        # the page changed after the approval: refused
        with pytest.raises(AppError) as e:
            browser._same_page(_ctx(approved={"page": "https://other.example/"}), s)
        assert e.value.code == "CHANGED_SINCE_APPROVAL"
    finally:
        browser.POOL.sessions.clear()
    with pytest.raises(AppError) as e:
        browser._click_preview({"ref": 1}, _ctx())
    assert e.value.code == "BROWSER_NO_PAGE"


def test_chromium_setup_runs_playwright_in_the_data_folder(tmp_path, monkeypatch):
    ran: list[int] = []
    monkeypatch.setattr(browser, "playwright_installed", lambda: True)
    setup = browser.ChromiumSetup(tmp_path, runner=lambda: ran.append(1) or 0)
    setup.start()
    for _ in range(200):
        if setup.state != "installing":
            break
        import time

        time.sleep(0.01)
    assert ran == [1] and setup.state == "idle"
    monkeypatch.setattr(browser, "playwright_installed", lambda: False)
    with pytest.raises(AppError) as e:
        setup.start()
    assert e.value.code == "BROWSER_EXTRA_MISSING"


def test_switch_in_agent_settings(client):
    r = client.put("/api/agent/settings", json={"browser": True}).json()
    assert r["settings"]["browser"] is True and "chromium" in r["browser"]
    assert client.put("/api/agent/settings", json={"browser": "yes"}).status_code == 400


# A real run in Chromium, on a page given to it directly (no network). Needs Chromium: set
# LLS_TEST_BROWSER_DATA_DIR to a data folder whose agent/browser-bin has it.
REAL = os.environ.get("LLS_TEST_BROWSER_DATA_DIR")


@pytest.mark.skipif(not REAL, reason="LLS_TEST_BROWSER_DATA_DIR not set")
def test_real_chromium_marks_items_clicks_and_types():
    browser.configure(Path(REAL))
    page_html = """<html><head><title>Rice prices</title></head><body>
      <h1>Rice prices</h1><p>Today: 12,000 kip per kg.</p>
      <a href="#more" onclick="document.body.insertAdjacentHTML('beforeend','<p>More shown</p>')">More</a>
      <input name="q" placeholder="Search">
      <input type="password" name="pw" placeholder="Password">
      <a href="http://127.0.0.1:8765/api/settings" id="local">Local</a>
    </body></html>"""

    async def run():
        s = await browser.POOL.session("real")
        try:
            await s.page.set_content(page_html)
            s.url = "about:blank"
            text = await browser.snapshot(s)
            assert "12,000 kip" in text and "Rice prices" in text
            refs = {it["text"]: it["ref"] for it in s.items}
            assert {"More", "Search", "Password", "Local"} <= set(refs)
            assert s.screenshot.startswith("data:image/jpeg;base64,")
            ctx = _ctx("real")
            after = await browser._click_run({"ref": refs["More"]}, ctx)
            assert "More shown" in after
            refs = {it["text"]: it["ref"] for it in s.items}
            await browser._type_run({"ref": refs["Search"], "text": "jasmine"}, ctx)
            assert await s.page.input_value('input[name="q"]') == "jasmine"
            with pytest.raises(AppError):
                await browser._type_run({"ref": refs["Password"], "text": "x"}, ctx)
            # a request to this PC is blocked by the filter
            ok = await s.page.evaluate(
                "() => fetch('http://127.0.0.1:8765/api/settings').then(() => true, () => false)"
            )
            assert ok is False
        finally:
            await browser.POOL.shutdown()

    asyncio.run(run())
