"""Every download can be cancelled, and what it left half-done is deleted (asked 2026-10-19)."""

import asyncio
import hashlib
import time
import types

import httpx
import respx

from app import extras
from app.agent import browser
from app.services import images, ocr, pyodide, updates, video
from app.voice import deps, models


def _until(check, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.01)
    return False


def test_video_setup_cancel_stops_and_deletes_the_partial_download(tmp_path):
    def runner(args, env, stdin, timeout):
        site = video.site_dir(tmp_path)
        (site / "torch").mkdir(parents=True, exist_ok=True)
        (site / "half.whl").write_bytes(b"x" * 100)
        while not setup._cancelled:  # a long pip run, until Cancel
            time.sleep(0.01)
        return -9

    setup = video.VideoSetup(tmp_path, runner=runner)
    setup.start()
    assert _until(lambda: (video.site_dir(tmp_path) / "half.whl").exists())
    setup.cancel()
    assert _until(lambda: setup.state == "idle")
    assert setup.error is None and not video.site_dir(tmp_path).exists()


def test_add_on_install_cancel(tmp_path):
    installer = extras.Installer(runner=lambda packages, out: (time.sleep(0.3), 1)[1])
    installer.start("ocr")
    installer.cancel()
    assert installer.job.state == "cancelled"
    assert _until(lambda: installer.job.returncode is not None)
    assert installer.job.state == "cancelled"  # pip's exit code does not turn it into "error"


def test_ocr_cancel_stops_between_files_and_inside_one(tmp_path):
    got: list[str] = []

    def downloader(url, target, sha, size):
        got.append(url)
        while not setup._stop.is_set():
            time.sleep(0.01)
        raise ocr.Cancelled

    setup = ocr.OcrSetup(tmp_path, downloader=downloader)
    setup.download_languages()
    assert _until(lambda: got)
    setup.cancel()
    assert _until(lambda: setup.state == "idle") and setup.error is None and len(got) == 1


@respx.mock
def test_ocr_download_cancel_deletes_the_part_file(tmp_path):
    stop = __import__("threading").Event()
    stop.set()
    respx.get("https://github.com/x/lao.traineddata").respond(content=b"x" * 1000)
    target = tmp_path / "lao.traineddata"
    try:
        ocr._download("https://github.com/x/lao.traineddata", target, "0" * 64, 1000, stop)
        raise AssertionError("not cancelled")
    except ocr.Cancelled:
        pass
    assert not target.exists() and not target.with_suffix(".traineddata.part").exists()


def test_chromium_cancel_removes_the_half_installed_browser(tmp_path, monkeypatch):
    monkeypatch.setattr(browser, "playwright_installed", lambda: True)
    browser.configure(tmp_path)
    half = browser.browsers_dir(tmp_path) / "chromium_headless_shell-1248"

    def runner():
        half.mkdir(parents=True)
        (half / "chrome.zip").write_bytes(b"x")
        while not setup._cancelled:
            time.sleep(0.01)
        return 1

    setup = browser.ChromiumSetup(tmp_path, runner=runner)
    setup.start()
    assert _until(half.exists)
    assert not browser.chromium_installed()  # no INSTALLATION_COMPLETE: not counted as installed
    setup.cancel()
    assert _until(lambda: setup.state == "idle") and setup.error is None and not half.exists()


async def _slow_bytes():
    for _ in range(200):
        await asyncio.sleep(0.01)
        yield b"x" * 1000


@respx.mock
async def test_picture_setup_cancel_deletes_the_part_file(tmp_path, monkeypatch):
    monkeypatch.setattr(images, "engine_installed", lambda d: True)
    respx.get(images.MODELS["sd15"]["url"]).mock(return_value=httpx.Response(200, content=_slow_bytes()))
    setup = images.ImageSetup(tmp_path)
    setup.start("sd15")
    for _ in range(100):
        await asyncio.sleep(0.01)
        if setup.progress["bytes"]:
            break
    setup.cancel()
    await setup.wait()
    assert setup.progress["state"] == "idle"
    assert not list(tmp_path.rglob("*.part"))


@respx.mock
async def test_python_download_cancel(tmp_path):
    respx.get(url__startswith=pyodide.BASE_URL).mock(return_value=httpx.Response(200, content=_slow_bytes()))
    setup = pyodide.PyodideSetup(tmp_path)
    setup.start()
    for _ in range(100):
        await asyncio.sleep(0.01)
        if setup.progress["bytes"]:
            break
    setup.cancel()
    await setup.wait()
    assert setup.progress["state"] == "idle" and not list(tmp_path.rglob("*.part"))


def test_update_download_cancel_deletes_the_partial_installer(tmp_path):
    big = b"MZ" * 2_000_000
    sums = f"{hashlib.sha256(big).hexdigest()}  LocalLLMStudio-Setup.exe\n"

    def slow():
        for i in range(0, len(big), 256 * 1024):
            time.sleep(0.02)
            yield big[i : i + 256 * 1024]

    def handle(request):
        if request.url.path.endswith("/SHA256SUMS"):
            return httpx.Response(200, text=sums)
        return httpx.Response(200, content=slow())

    updater = updates.Updater(tmp_path, transport=httpx.MockTransport(handle))
    base = "https://github.com/Tompmk/local-llm-studio-download/releases/download/v9.9.9/"
    release = {"newer": True, "version": "9.9.9", "checksums": base + "SHA256SUMS",
               "installer": {"url": base + "LocalLLMStudio-Setup.exe", "size": len(big)}}  # fmt: skip
    job = updater.start(release)
    assert _until(lambda: job.done_bytes > 0)
    updater.cancel()
    assert _until(lambda: not list((tmp_path / "9.9.9").glob("*.partial")))
    assert job.state == "cancelled" and job.path is None


def test_voice_model_download_cancel(tmp_path, monkeypatch):
    monkeypatch.setattr(deps, "require", lambda *m: None)

    def fetch(job, repo, pinned):
        (job.path / "model.bin").write_bytes(b"x" * 10)
        job.proc = types.SimpleNamespace(kill=lambda: None)
        while job.state != "cancelled":
            time.sleep(0.01)

    dl = models.Downloads(tmp_path, fetch=fetch)
    monkeypatch.setattr(dl, "repo_size", lambda repo: 10)
    job = dl.start("whisper", "small")
    assert _until(lambda: (job.path / "model.bin").exists())
    dl.cancel("whisper", "small")
    assert _until(lambda: not job.path.exists())
    assert dl.status("whisper", "small")["state"] == "missing"
