"""Text from uploaded files: PDF (pypdf), DOCX (zip + defusedxml), TXT/MD.

Files come from the user but may have come from anywhere, so sizes are checked before anything
is unpacked, and XML is parsed with defusedxml (no entity expansion, no external entities).
"""

import io
import zipfile
from pathlib import PurePath

from ..errors import AppError
from . import deps

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_DOCX_XML_BYTES = 50 * 1024 * 1024  # uncompressed word/document.xml (zip-bomb guard)
TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def file_type(filename: str) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext not in TYPES:
        raise AppError("FILE_TYPE_NOT_SUPPORTED", ext=ext or "?")
    return ext


def _text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8-sig", errors="replace")


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except (PdfReadError, ValueError, KeyError) as e:
        raise AppError("FILE_UNREADABLE", detail=str(e)[:200]) from e


def _docx(data: bytes) -> str:
    from defusedxml import ElementTree

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            info = z.getinfo("word/document.xml")
            if info.file_size > MAX_DOCX_XML_BYTES:
                raise AppError("FILE_TOO_LARGE", limit=MAX_DOCX_XML_BYTES)
            root = ElementTree.fromstring(z.read(info))
    except AppError:
        raise
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError, ValueError) as e:
        raise AppError("FILE_UNREADABLE", detail=str(e)[:200]) from e
    paragraphs = []
    for p in root.iter(f"{W}p"):
        parts = []
        for node in p.iter():
            if node.tag == f"{W}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{W}tab":
                parts.append("\t")
            elif node.tag in (f"{W}br", f"{W}cr"):
                parts.append("\n")
        paragraphs.append("".join(parts))
    return "\n\n".join(p for p in paragraphs if p.strip())


def extract_text(filename: str, data: bytes) -> str:
    deps.require()
    if len(data) > MAX_UPLOAD_BYTES:
        raise AppError("FILE_TOO_LARGE", limit=MAX_UPLOAD_BYTES)
    ext = file_type(filename)
    if ext == ".pdf":
        text = _pdf(data)
    elif ext == ".docx":
        text = _docx(data)
    else:
        text = _text(data)
    text = text.replace("\x00", "")
    if not text.strip():
        raise AppError("DOCUMENT_EMPTY")
    return text
