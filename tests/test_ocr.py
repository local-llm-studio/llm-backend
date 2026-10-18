"""OCR (Phase 14 item 114): scanned PDFs and photos of pages read by Tesseract on this PC."""

import hashlib
import io
import json
import subprocess

import httpx
import pytest
import respx

from app.errors import AppError
from app.rag import parse
from app.services import ocr
from tests.test_attachments import PNG, upload
from tests.test_chats_streaming import OLLAMA, mock_ollama_reply, new_chat


@pytest.fixture
def tesseract(tmp_path, monkeypatch):
    """A Tesseract that looks installed (an exe file and the language files at their sizes);
    running it is faked: it records the arguments and answers with fixed text."""
    exe = tmp_path / "bin" / "tesseract.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"MZ")
    data_dir = tmp_path / "data"
    folder = ocr.tessdata_dir(data_dir)
    folder.mkdir(parents=True)
    for name, (_, size) in ocr.LANGUAGES.items():
        with (folder / f"{name}.traineddata").open("wb") as f:
            f.truncate(size)
    ocr.configure(data_dir, lambda: str(exe))
    calls: list[dict] = []

    def fake_run(args, **kw):
        calls.append({"args": args, **kw})
        return subprocess.CompletedProcess(args, 0, stdout="ສະບາຍດີ ปี 2026\x0c".encode(), stderr=b"")

    monkeypatch.setattr(ocr.subprocess, "run", fake_run)
    yield calls
    ocr.configure(tmp_path / "none", lambda: "")


def test_not_ready_without_tesseract_or_language_files(tesseract, tmp_path, monkeypatch):
    ocr.configure(tmp_path / "no-languages", lambda: "")  # Tesseract may exist, the language files do not
    assert not ocr.ready()
    with pytest.raises(AppError) as e:
        ocr.image_text(PNG)
    assert e.value.code == "OCR_NOT_READY"
    monkeypatch.setattr(ocr, "find_tesseract", lambda setting="": None)
    assert not ocr.ready()


def test_reads_an_image_with_fixed_arguments_and_no_shell(tesseract):
    assert ocr.ready()
    assert ocr.image_text(PNG) == "ສະບາຍດີ ปี 2026"
    call = tesseract[0]
    assert call["args"][1:5] == ["stdin", "stdout", "-l", "lao+tha+eng"]
    assert "--tessdata-dir" in call["args"] and call["input"] == PNG
    assert call.get("shell") in (None, False) and call["timeout"] == ocr.TIMEOUT_S


def test_failure_and_timeout_are_reported(tesseract, monkeypatch):
    monkeypatch.setattr(
        ocr.subprocess, "run", lambda args, **kw: subprocess.CompletedProcess(args, 1, b"", b"bad image")
    )
    with pytest.raises(AppError) as e:
        ocr.image_text(PNG)
    assert e.value.code == "OCR_FAILED"

    def slow(args, **kw):
        raise subprocess.TimeoutExpired(args, kw["timeout"])

    monkeypatch.setattr(ocr.subprocess, "run", slow)
    with pytest.raises(AppError) as e:
        ocr.image_text(PNG)
    assert e.value.params["reason"] == "timeout"


def test_a_pdf_of_scans_is_read_by_ocr_or_refused_with_a_hint(tesseract, monkeypatch, tmp_path):
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    w.write(buf)
    blank = buf.getvalue()
    assert ocr.wants_ocr([""]) and not ocr.wants_ocr(["a page with plenty of real text on it, more than enough"])
    # with OCR: pages without text are read
    assert parse.extract_text("scan.pdf", blank) == "ສະບາຍດີ ปี 2026"
    # without OCR: a hint instead of "empty"
    ocr.configure(tmp_path / "none", lambda: "")
    monkeypatch.setattr(ocr, "find_tesseract", lambda setting="": None)
    with pytest.raises(AppError) as e:
        parse.extract_text("scan.pdf", blank)
    assert e.value.code == "PDF_NEEDS_OCR"


def test_photos_of_pages_go_to_knowledge_by_ocr(tesseract):
    assert parse.file_type("page.JPG") == ".jpg"
    assert parse.extract_text("page.png", PNG) == "ສະບາຍດີ ปี 2026"


@respx.mock
def test_a_model_that_cannot_see_gets_the_text_of_an_attached_image(client, tesseract):
    route = mock_ollama_reply("ok")
    respx.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion"]})
    chat = new_chat(client)
    a = upload(client, "receipt.png", PNG)
    client.post(f"/api/chats/{chat['id']}/messages", json={"content": "What does it say?", "attachment_ids": [a["id"]]})
    user = json.loads(route.calls[0].request.content)["messages"][-1]
    assert "ສະບາຍດີ ปี 2026" in user["content"] and 'name="receipt.png"' in user["content"]
    assert "cannot see images" not in user["content"]


@respx.mock
def test_downloads_are_pinned_and_a_bad_file_is_not_kept(tmp_path):
    good = b"language data"
    url = "https://raw.githubusercontent.com/x/lao.traineddata"
    respx.get(url).respond(content=good)
    target = tmp_path / "lao.traineddata"
    ocr._download(url, target, hashlib.sha256(good).hexdigest(), len(good))
    assert target.read_bytes() == good
    with pytest.raises(AppError) as e:
        ocr._download(url, tmp_path / "bad", "0" * 64, len(good))
    assert e.value.params["reason"] == "checksum" and not (tmp_path / "bad").exists()
    respx.get("https://example.com/x").respond(content=good)
    with pytest.raises(AppError):
        ocr._download("https://example.com/x", tmp_path / "other", hashlib.sha256(good).hexdigest(), len(good))
    with pytest.raises(httpx.HTTPError):
        respx.get("https://github.com/missing").respond(404)
        ocr._download("https://github.com/missing", tmp_path / "m", "0" * 64, 1)


def test_setup_downloads_the_languages_and_opens_the_installer(tmp_path):
    got: list[str] = []
    opened: list[str] = []

    def downloader(url, target, sha, size):
        got.append(url)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            f.truncate(size)

    setup = ocr.OcrSetup(tmp_path, downloader=downloader, opener=lambda p: opened.append(p.name))
    setup.download_languages()
    for _ in range(200):
        if setup.state == "idle":
            break
        import time

        time.sleep(0.01)
    assert setup.state == "idle" and len(got) == 3 and all(ocr.TESSDATA_COMMIT in u for u in got)
    assert ocr.languages_ready(tmp_path) == list(ocr.LANGUAGES)
    setup.install_tesseract()
    for _ in range(200):
        if opened:
            break
        import time

        time.sleep(0.01)
    assert opened == [ocr.INSTALLER["url"].rsplit("/", 1)[1]]


def test_status_and_path_setting(client, tmp_path):
    status = client.get("/api/ocr").json()
    assert status["needed"] == ["lao", "tha", "eng"] and "ready" in status
    assert client.patch("/api/settings", json={"ocr.tesseract_path": "C:/nope/tesseract.exe"}).status_code == 400
    exe = tmp_path / "tesseract.exe"
    exe.write_bytes(b"MZ")
    assert client.patch("/api/settings", json={"ocr.tesseract_path": str(exe)}).status_code == 200
    assert client.get("/api/ocr").json()["tesseract"] == str(exe)
