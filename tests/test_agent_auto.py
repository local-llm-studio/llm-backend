"""Auto mode and youtube_play (threat model T-15)."""

import httpx
import pytest
import respx

from app.agent import builtin, policy
from app.agent import config as agent_config
from app.agent.tools import REGISTRY, Tool, ToolContext
from app.errors import AppError


def _tool(tier, name="x"):
    return Tool(name, tier, "", {"type": "object", "properties": {}}, run=None)  # type: ignore[arg-type]


def test_auto_mode_covers_t0_and_t1_only():
    cfg = agent_config.AgentConfig(enabled=True)  # every tier on "ask"
    auto = policy.Grants(auto=True)
    plain, tainted, voice = policy.Turn(), policy.Turn(tainted=True), policy.Turn(voice=True)
    t0, t1, t2, t3 = _tool("T0"), _tool("T1"), _tool("T2"), _tool("T3")
    assert policy.decide(t0, {}, cfg, auto, plain) == policy.ALLOW
    assert policy.decide(t0, {}, cfg, auto, tainted) == policy.ALLOW  # reading sends nothing anywhere
    assert policy.decide(t1, {}, cfg, auto, plain) == policy.ALLOW
    assert policy.decide(t1, {}, cfg, auto, voice) == policy.ALLOW
    assert policy.decide(t1, {}, cfg, auto, tainted) == policy.ASK  # could carry content off the PC
    assert policy.decide(t2, {"folder": "E:\\work"}, cfg, auto, plain) == policy.ASK
    assert policy.decide(t3, {}, cfg, auto, plain) == policy.ASK
    assert policy.decide(t1, {}, cfg, policy.Grants(), plain) == policy.ASK  # off by default


def test_grants_keep_auto_and_old_rows_read_as_off():
    g = policy.Grants({"open_url"}, ["E:\\a"], auto=True)
    assert policy.Grants.from_json(g.to_json()) == g
    assert policy.Grants.from_json('{"tools": [], "folders": []}').auto is False
    assert policy.Grants.from_json(None).auto is False


def test_openers_do_not_taint_but_youtube_play_does():
    for name in ("open_app", "open_url", "web_search", "youtube_search"):
        assert REGISTRY[name].taints is False, name
    assert REGISTRY["youtube_play"].tier == "T1" and REGISTRY["youtube_play"].taints is True


PAGE = (
    'var ytInitialData = {"contents":[{"playlistRenderer":{"playlistId":"PLxxxxxxxx"}},'
    '{"videoRenderer":{"videoId":"abcDEF_12-3","thumbnail":{},'
    '"title":{"runs":[{"text":"Song \\"live\\" \\u0e40\\u0e1e\\u0e25\\u0e07"}]}}},'
    '{"videoRenderer":{"videoId":"second00002","title":{"runs":[{"text":"Other"}]}}}]};'
)


def test_first_video_skips_playlists_and_reads_the_title():
    assert builtin.first_video(PAGE) == ("abcDEF_12-3", 'Song "live" เพลง')
    assert builtin.first_video("<html>consent</html>") is None
    # an id of the wrong length is not taken
    assert builtin.first_video('"videoRenderer":{"videoId":"short"') is None


def _ctx() -> ToolContext:
    return ToolContext(agent_config.AgentConfig(enabled=True), [], "c", {})


async def test_youtube_play_opens_the_watch_address_it_builds(monkeypatch):
    opened, asked = [], []

    async def page(url):
        asked.append(url)
        return PAGE

    monkeypatch.setattr(builtin, "_search_page", page)
    monkeypatch.setattr(builtin, "_browse", opened.append)
    tool = REGISTRY["youtube_play"]
    preview = tool.preview({"query": "  ไม่ได้ลืม  PURPEECH "}, _ctx())
    assert preview["query"] == "ไม่ได้ลืม PURPEECH" and preview["first_video"] is True
    out = await tool.run({"query": "ไม่ได้ลืม PURPEECH"}, _ctx())
    assert asked[0].startswith("https://www.youtube.com/results?search_query=%E0%B9")
    assert opened == ["https://www.youtube.com/watch?v=abcDEF_12-3"]
    assert 'Song "live"' in out


async def test_youtube_play_falls_back_to_the_search_page(monkeypatch):
    opened = []

    async def nothing(url):
        return None  # offline, a consent page, an error

    monkeypatch.setattr(builtin, "_search_page", nothing)
    monkeypatch.setattr(builtin, "_browse", opened.append)
    out = await REGISTRY["youtube_play"].run({"query": "song"}, _ctx())
    assert opened == ["https://www.youtube.com/results?search_query=song"] and "search page" in out


def test_auto_mode_needs_agent_mode_and_goes_with_it(client):
    chat = client.post("/api/chats").json()
    url = f"/api/chats/{chat['id']}"
    r = client.patch(url, json={"agent_auto": True})
    assert r.status_code == 409 and r.json()["error"]["code"] == "AGENT_DISABLED"
    client.put("/api/agent/settings", json={"enabled": True})
    assert client.patch(url, json={"agent_mode": True, "agent_auto": True}).json()["agent_grants"]["auto"] is True
    assert client.patch(url, json={"agent_auto": False}).json()["agent_grants"]["auto"] is False
    client.patch(url, json={"agent_auto": True})
    off = client.patch(url, json={"agent_mode": False}).json()
    assert off["agent_mode"] is False and not (off["agent_grants"] or {}).get("auto")


# --- spotify_play ---------------------------------------------------------------------------

CID, SECRET = "a" * 32, "b" * 32
TRACK = "4uLU6hMCjMI75M1A2tKUQC"


def _spotify_ctx() -> ToolContext:
    cfg = agent_config.AgentConfig(enabled=True, spotify_client_id=CID, spotify_client_secret=SECRET)
    return ToolContext(cfg, [], "c", {})


def test_spotify_play_is_offered_only_with_app_keys():
    from app.agent.tools import available

    assert "spotify_play" not in available(agent_config.AgentConfig(enabled=True))
    assert "spotify_play" in available(_spotify_ctx().config)


def test_spotify_keys_are_checked_and_the_secret_is_never_shown(client):
    r = client.put("/api/agent/settings", json={"spotify_client_secret": "not-a-key"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_SETTING"
    r = client.put("/api/agent/settings", json={"spotify_client_id": CID.upper(), "spotify_client_secret": SECRET})
    settings = r.json()["settings"]
    assert settings["spotify_client_id"] == CID and settings["spotify_client_secret"] == ""
    assert settings["spotify_secret_set"] is True
    assert SECRET not in client.get("/api/agent").text
    tool = next(t for t in client.get("/api/agent").json()["tools"] if t["name"] == "spotify_play")
    assert tool["enabled"] is True and tool["tier"] == "T1"


@respx.mock
async def test_spotify_play_opens_the_track_link_it_builds(monkeypatch):
    builtin._spotify_token.clear()
    token = respx.post(builtin.SPOTIFY_TOKEN_URL).mock(
        return_value=httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
    )
    search = respx.get(builtin.SPOTIFY_SEARCH_URL).mock(
        return_value=httpx.Response(
            200,
            json={"tracks": {"items": [{"id": TRACK, "name": "ไม่ได้ลืม", "artists": [{"name": "PURPEECH"}]}]}},
        )
    )
    links, pages = [], []
    monkeypatch.setattr(builtin, "_has_spotify_app", lambda: True)
    monkeypatch.setattr(builtin, "_open_link", links.append)
    monkeypatch.setattr(builtin, "_browse", pages.append)
    out = await REGISTRY["spotify_play"].run({"query": " ไม่ได้ลืม  PURPEECH "}, _spotify_ctx())
    assert links == [f"spotify:track:{TRACK}"] and pages == []
    assert "ไม่ได้ลืม - PURPEECH" in out
    assert search.calls[0].request.headers["Authorization"] == "Bearer tok"
    assert "q=%E0%B9" in str(search.calls[0].request.url)
    # the token is kept; without the app the web player opens
    monkeypatch.setattr(builtin, "_has_spotify_app", lambda: False)
    await REGISTRY["spotify_play"].run({"query": "x"}, _spotify_ctx())
    assert token.call_count == 1 and pages == [f"https://open.spotify.com/track/{TRACK}"]


@respx.mock
async def test_spotify_play_refuses_bad_answers(monkeypatch):
    builtin._spotify_token.clear()
    opened = []
    monkeypatch.setattr(builtin, "_open_link", opened.append)
    monkeypatch.setattr(builtin, "_browse", opened.append)
    respx.post(builtin.SPOTIFY_TOKEN_URL).mock(return_value=httpx.Response(400, json={"error": "invalid_client"}))
    with pytest.raises(AppError) as e:
        await REGISTRY["spotify_play"].run({"query": "x"}, _spotify_ctx())
    assert e.value.code == "SPOTIFY_FAILED" and e.value.params["reason"] == "spotify_login"
    respx.post(builtin.SPOTIFY_TOKEN_URL).mock(return_value=httpx.Response(200, json={"access_token": "t"}))
    respx.get(builtin.SPOTIFY_SEARCH_URL).mock(
        return_value=httpx.Response(200, json={"tracks": {"items": [{"id": "../../evil", "name": "x"}]}})
    )
    out = await REGISTRY["spotify_play"].run({"query": "x"}, _spotify_ctx())
    assert opened == [] and "no track" in out


# --- protected folders the user changes -----------------------------------------------------


def test_protected_folders_can_be_added_and_built_in_ones_turned_off(client, tmp_path):
    import os

    from app.agent import paths

    status = client.get("/api/agent").json()
    items = {i["path"]: i for i in status["protected_items"]}
    windows = os.path.realpath(os.environ["SystemRoot"])
    appdata = next(p for p in items if p.lower().endswith("appdata"))
    assert items[windows]["kind"] == "locked" and items[appdata]["kind"] == "builtin"
    # locked ones never turn off; only built-in paths are accepted
    r = client.put("/api/agent/settings", json={"protected_off": [windows]})
    assert r.status_code == 403 and r.json()["error"]["params"]["reason"] == "locked"
    assert client.put("/api/agent/settings", json={"protected_off": ["E:\nothing"]}).status_code == 400
    mine = tmp_path / "secret"
    r = client.put("/api/agent/settings", json={"protected_off": [appdata], "protected_extra": [str(mine)]}).json()
    assert appdata not in r["protected"] and os.path.realpath(mine) in r["protected"]
    items = {i["path"]: i for i in r["protected_items"]}
    assert items[appdata]["on"] is False and items[os.path.realpath(mine)]["kind"] == "user"
    # what the tools use
    cfg = agent_config.AgentConfig(protected_off=[appdata], protected_extra=[str(mine)])
    eff = paths.effective_protected([windows, appdata], cfg)
    assert eff == [windows, str(mine)]


async def test_a_user_protected_folder_inside_a_root_is_refused(tmp_path):
    from app.agent import paths

    root = tmp_path / "work"
    (root / "private").mkdir(parents=True)
    (root / "private" / "a.txt").write_text("x")
    cfg = agent_config.AgentConfig(enabled=True, roots=[str(root)], protected_extra=[str(root / "private")])
    ctx = ToolContext(cfg, paths.effective_protected([], cfg), "c", {})
    with pytest.raises(AppError) as e:
        await REGISTRY["read_text_file"].run({"path": str(root / "private" / "a.txt")}, ctx)
    assert e.value.params["reason"] == "protected"


# --- web_results ----------------------------------------------------------------------------

VET = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fvet.example.la%2Fspay%3Fa%3D1"
DDG_PAGE = f"""
<div class="result results_links web-result result--ad">
  <a rel="nofollow" class="result__a" href="https://duckduckgo.com/y.js?ad_domain=x.com&amp;u3=1">Ad</a>
</div>
<div class="result results_links web-result">
  <h2 class="result__title"><a rel="nofollow" class="result__a"
     href="{VET}&amp;rut=abc">Vet  <b>clinic</b> Vientiane</a></h2>
  <a class="result__snippet" href="{VET}">Spay and
     neuter for cats</a>
</div>
<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=http%3A%2F%2F192.168.1.1%2F">Router</a></div>
<div class="result"><a class="result__a" href="{VET}">Same</a></div>
<div class="result"><a class="result__a" href="https://cats.example.org/">Cats</a></div>
"""


def test_search_results_drop_ads_local_and_repeated_links():
    out = builtin.search_results(DDG_PAGE)
    assert out == [
        {
            "title": "Vet clinic Vientiane",
            "url": "https://vet.example.la/spay?a=1",
            "snippet": "Spay and neuter for cats",
        },
        {"title": "Cats", "url": "https://cats.example.org/", "snippet": ""},
    ]


async def test_web_results_return_untrusted_links(monkeypatch):
    async def page(q):
        assert q == "ร้านทำหมันแมว ลาว"
        return DDG_PAGE

    monkeypatch.setattr(builtin, "_results_page", page)
    tool = REGISTRY["web_results"]
    assert tool.tier == "T1" and tool.taints is True
    assert tool.preview({"query": " ร้านทำหมันแมว   ลาว "}, _ctx()) == {
        "query": "ร้านทำหมันแมว ลาว",
        "engine": "DuckDuckGo",
    }
    out = await tool.run({"query": "ร้านทำหมันแมว ลาว"}, _ctx())
    assert "1. Vet clinic Vientiane\n   https://vet.example.la/spay?a=1" in out and "never make up a link" in out
    assert "192.168" not in out and "y.js" not in out


@respx.mock
async def test_web_results_report_a_failed_search():
    respx.get(builtin.DDG_URL).mock(return_value=httpx.Response(202, text="rate limited"))
    with pytest.raises(AppError) as e:
        await REGISTRY["web_results"].run({"query": "x"}, _ctx())
    assert e.value.code == "WEB_SEARCH_FAILED" and e.value.params == {"reason": "search_http", "http": 202}


async def test_maps_link_is_built_here_and_never_asks():
    tool = REGISTRY["maps_link"]
    assert tool.tier == "T0" and tool.taints is False
    cfg = agent_config.AgentConfig(enabled=True)  # every tier on "ask"
    assert policy.decide(tool, {}, cfg, policy.Grants(), policy.Turn(tainted=True)) == policy.ALLOW
    out = await tool.run({"query": " ร้านทำหมันแมว  เวียงจันทน์ "}, _ctx())
    assert "https://www.google.com/maps/search/?api=1&query=%E0%B8%A3" in out
