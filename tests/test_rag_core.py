"""Knowledge page building blocks: parsing, chunking, the vector store and embeddings."""

import io
import json
import zipfile

import httpx
import pytest
import respx

from app.errors import AppError
from app.providers.lmstudio import LMStudioProvider
from app.providers.ollama import OllamaProvider
from app.rag import deps, parse
from app.rag.chunk import split
from app.rag.store import VectorStore

OLLAMA = "http://localhost:11434"
LMS = "http://localhost:1234"
needs_rag = pytest.mark.skipif(deps.missing() is not None, reason="rag extra not installed")


def docx(paragraphs: list[str], extra_xml: str = "") -> bytes:
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = f'<?xml version="1.0"?>{extra_xml}<w:document xmlns:w="{w}"><w:body>{body}</w:body></w:document>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def pdf(text: str) -> bytes:
    """A one-page PDF with a text layer (Helvetica, ASCII only)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


# ---- chunking ----


def test_split_prefers_paragraphs_and_overlaps():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    chunks = split(text, size=1000, overlap=150)
    assert len(chunks) > 1 and all(len(c) <= 1000 for c in chunks)
    assert chunks[0].endswith("word")  # cut at a paragraph end, not mid-word
    assert chunks[1][:20] in text and chunks[0][-100:].split()[-1] in chunks[1]  # overlap


def test_split_lao_and_thai_without_spaces():
    lao = "ສະບາຍດີ" * 400  # no spaces at all
    chunks = split(lao, size=1000, overlap=150)
    assert all(len(c) <= 1000 for c in chunks) and "".join(chunks).count("ສະບາຍດີ") >= 400
    assert split("   \n\n ") == []


# ---- parsing ----


@needs_rag
def test_extract_txt_docx_pdf():
    assert parse.extract_text("a.txt", "ສະບາຍດີ\r\nline".encode()) == "ສະບາຍດີ\r\nline"
    assert parse.extract_text("a.md", "ทดสอบ".encode("utf-16")) == "ทดสอบ"
    assert parse.extract_text("a.DOCX", docx(["First", "ທີສອງ"])) == "First\n\nທີສອງ"
    assert "Hello PDF" in parse.extract_text("a.pdf", pdf("Hello PDF"))


@needs_rag
def test_extract_rejects_bad_files():
    cases = [
        ("a.exe", b"MZ", "FILE_TYPE_NOT_SUPPORTED"),
        ("a.txt", b"   ", "DOCUMENT_EMPTY"),
        ("a.pdf", b"not a pdf", "FILE_UNREADABLE"),
        ("a.docx", b"not a zip", "FILE_UNREADABLE"),
        ("a.txt", b"x" * (parse.MAX_UPLOAD_BYTES + 1), "FILE_TOO_LARGE"),
    ]
    for name, data, code in cases:
        with pytest.raises(AppError) as e:
            parse.extract_text(name, data)
        assert e.value.code == code, name


@needs_rag
def test_docx_entity_bomb_and_zip_bomb_are_refused(monkeypatch):
    bomb = '<!DOCTYPE d [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
    with pytest.raises(AppError) as e:
        parse.extract_text("a.docx", docx(["&b;"], extra_xml=bomb))
    assert e.value.code == "FILE_UNREADABLE"  # defusedxml refuses entity declarations

    monkeypatch.setattr(parse, "MAX_DOCX_XML_BYTES", 100)
    with pytest.raises(AppError) as e:
        parse.extract_text("a.docx", docx(["x" * 500]))
    assert e.value.code == "FILE_TOO_LARGE"


def test_missing_extra_reports_the_install_command(monkeypatch):
    monkeypatch.setattr(deps, "MODULES", ("surely_not_installed_module",))
    with pytest.raises(AppError) as e:
        deps.require()
    assert e.value.code == "RAG_EXTRA_MISSING" and "rag" in e.value.params["command"]


# ---- vector store ----


@needs_rag
def test_vector_store_search_delete_and_sizes(tmp_path):
    store = VectorStore(tmp_path / "knowledge" / "vectors.db")
    assert store.search([1.0, 0.0, 0.0], 3) == []
    store.add(["a", "b", "c"], [[1, 0, 0], [0, 1, 0], [0.7, 0.7, 0]])
    store.add(["x"], [[1, 0, 0, 0]])  # another model's size lives in its own table
    hits = store.search([1.0, 0.1, 0.0], 2)
    assert [h[0] for h in hits] == ["a", "c"] and hits[0][1] < hits[1][1]
    store.delete(["a", "x"])
    assert [h[0] for h in store.search([1.0, 0.0, 0.0], 5)] == ["c", "b"]
    assert store.search([1.0, 0.0, 0.0, 0.0], 5) == []


# ---- embeddings ----


@respx.mock
async def test_ollama_embed():
    route = respx.post(f"{OLLAMA}/api/embed").respond(json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
    vectors = await OllamaProvider(OLLAMA).embed("bge-m3", ["a", "b"])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert json.loads(route.calls[0].request.content) == {"model": "bge-m3", "input": ["a", "b"]}

    respx.post(f"{OLLAMA}/api/embed").respond(404, text='{"error":"model \\"x\\" not found"}')
    with pytest.raises(AppError) as e:
        await OllamaProvider(OLLAMA).embed("x", ["a"])
    assert e.value.code == "MODEL_NOT_FOUND"
    respx.post(f"{OLLAMA}/api/embed").respond(json={"embeddings": [[0.1]]})
    with pytest.raises(AppError) as e:
        await OllamaProvider(OLLAMA).embed("m", ["a", "b"])  # wrong count
    assert e.value.code == "EMBED_FAILED"


@respx.mock
async def test_lmstudio_embed_and_embedding_models():
    respx.post(f"{LMS}/v1/embeddings").respond(
        json={"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}
    )
    assert await LMStudioProvider(LMS).embed("e", ["a", "b"]) == [[1.0], [2.0]]
    respx.get(f"{LMS}/api/v1/models").respond(
        json={
            "models": [
                {"type": "llm", "key": "gemma"},
                {"type": "embedding", "key": "text-embedding-bge-m3", "size_bytes": 5},
            ]
        }
    )
    models = await LMStudioProvider(LMS).list_embedding_models()
    assert [(m.name, m.size_bytes) for m in models] == [("text-embedding-bge-m3", 5)]
    respx.post(f"{LMS}/v1/embeddings").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(AppError) as e:
        await LMStudioProvider(LMS).embed("e", ["a"])
    assert e.value.code == "PROVIDER_UNREACHABLE"
