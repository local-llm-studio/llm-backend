"""Text from uploaded files: PDF (pypdf), DOCX, XLSX and PPTX (zip + defusedxml), TXT/MD.
Scanned PDF pages and photos of pages are read by OCR (Tesseract) when it is
set up; without it they are refused with a hint (PDF_NEEDS_OCR / OCR_NOT_READY).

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
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    # photos of pages: their text is read by OCR
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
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

    from ..services import ocr

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
    except (PdfReadError, ValueError, KeyError) as e:
        raise AppError("FILE_UNREADABLE", detail=str(e)[:200]) from e
    if ocr.wants_ocr(pages):
        # mostly scans: read the pages without text by OCR, when it is set up
        if ocr.ready() and ocr.pdf_extra_installed():
            pages = ocr.pdf_pages_text(data, pages)
        elif not any(p.strip() for p in pages):
            raise AppError("PDF_NEEDS_OCR", 422)
    return "\n\n".join(pages)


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


# --- Excel and PowerPoint, read like DOCX: zip + defusedxml, sizes capped ---

MAX_PART_BYTES = 50 * 1024 * 1024  # one uncompressed XML part
MAX_TOTAL_BYTES = 200 * 1024 * 1024  # all parts read from one file
MAX_SHEETS = 20
MAX_ROWS = 2_000  # per sheet
MAX_COLS = 100
MAX_SLIDES = 300
SS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
OREL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
DRAW = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


class _Parts:
    """Reads XML parts of an Office file, refusing zip bombs."""

    def __init__(self, data: bytes):
        try:
            self.zip = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as e:
            raise AppError("FILE_UNREADABLE", detail=str(e)[:200]) from e
        self.total = 0

    def names(self) -> list[str]:
        return self.zip.namelist()

    def xml(self, name: str, required: bool = True):
        from defusedxml import ElementTree

        try:
            info = self.zip.getinfo(name)
        except KeyError as e:
            if not required:
                return None
            raise AppError("FILE_UNREADABLE", detail=f"missing {name}") from e
        self.total += info.file_size
        if info.file_size > MAX_PART_BYTES or self.total > MAX_TOTAL_BYTES:
            raise AppError("FILE_TOO_LARGE", limit=MAX_PART_BYTES)
        try:
            return ElementTree.fromstring(self.zip.read(info))
        except (ElementTree.ParseError, ValueError, zipfile.BadZipFile) as e:
            raise AppError("FILE_UNREADABLE", detail=str(e)[:200]) from e


def _col(ref: str) -> int:
    """Column number (0-based) of a cell reference such as "C12"."""
    n = 0
    for ch in ref:
        if not ch.isalpha():
            break
        n = n * 26 + (ord(ch.upper()) - 64)
    return max(n - 1, 0)


def _csv_cell(v: str) -> str:
    return f'"{v.replace(chr(34), chr(34) * 2)}"' if any(c in v for c in ',"\n\r') else v


def xlsx_sheets(data: bytes, max_rows: int = MAX_ROWS):
    """(sheet name, rows of cell texts, more rows left out) for each sheet, at most MAX_SHEETS
    (then a last (None, [], True)); rows without any text are skipped."""
    parts = _Parts(data)
    shared: list[str] = []
    ss = parts.xml("xl/sharedStrings.xml", required=False)
    if ss is not None:
        for si in ss.iter(f"{SS}si"):
            shared.append("".join(t.text or "" for t in si.iter(f"{SS}t")))
    book = parts.xml("xl/workbook.xml")
    rels = parts.xml("xl/_rels/workbook.xml.rels", required=False)
    targets = {}
    if rels is not None:
        for r in rels.iter(f"{REL}Relationship"):
            target = r.get("Target", "").lstrip("/")
            targets[r.get("Id")] = target if target.startswith("xl/") else f"xl/{target}"
    for i, sheet in enumerate(book.iter(f"{SS}sheet")):
        if i == MAX_SHEETS:
            yield None, [], True  # the file has more sheets
            return
        path = targets.get(sheet.get(f"{OREL}id")) or f"xl/worksheets/sheet{i + 1}.xml"
        root = parts.xml(path, required=False)
        if root is None:
            continue
        rows: list[list[str]] = []
        more = False
        for row in root.iter(f"{SS}row"):
            if len(rows) == max_rows:
                more = True
                break
            cells: dict[int, str] = {}
            for c in row.iter(f"{SS}c"):
                col = _col(c.get("r", ""))
                if col >= MAX_COLS:
                    continue
                kind, v = c.get("t"), c.find(f"{SS}v")
                if kind == "s" and v is not None and (v.text or "").isdigit():
                    idx = int(v.text)
                    value = shared[idx] if idx < len(shared) else ""
                elif kind == "inlineStr":
                    value = "".join(t.text or "" for t in c.iter(f"{SS}t"))
                elif kind == "b" and v is not None:
                    value = "TRUE" if v.text == "1" else "FALSE"
                else:
                    value = v.text or "" if v is not None else ""
                cells[col] = value.strip()
            if any(cells.values()):
                rows.append([cells.get(k, "") for k in range(max(cells) + 1)])
        yield sheet.get("name") or str(i + 1), rows, more


def _xlsx(data: bytes) -> str:
    out = []
    for name, rows, more in xlsx_sheets(data):
        if name is None:
            out.append(f"[{MAX_SHEETS} sheets shown; the file has more]")
            break
        lines = [",".join(_csv_cell(v) for v in row) for row in rows]
        if more:
            lines.append(f"[first {MAX_ROWS} rows shown]")
        out.append(f"## Sheet: {name}\n" + "\n".join(lines))
    return "\n\n".join(out)


def _pptx(data: bytes) -> str:
    parts = _Parts(data)
    slides = sorted(
        (n for n in parts.names() if n.startswith("ppt/slides/slide") and n.endswith(".xml")),
        key=lambda n: int("".join(ch for ch in n.rsplit("/", 1)[-1] if ch.isdigit()) or 0),
    )
    out = []
    for i, name in enumerate(slides[:MAX_SLIDES], 1):
        root = parts.xml(name)
        lines = []
        for p in root.iter(f"{DRAW}p"):
            line = "".join(t.text or "" for t in p.iter(f"{DRAW}t")).strip()
            if line:
                lines.append(line)
        if lines:
            out.append(f"## Slide {i}\n" + "\n".join(lines))
    return "\n\n".join(out)


def extract_text(filename: str, data: bytes) -> str:
    deps.require()
    if len(data) > MAX_UPLOAD_BYTES:
        raise AppError("FILE_TOO_LARGE", limit=MAX_UPLOAD_BYTES)
    ext = file_type(filename)
    if ext == ".pdf":
        text = _pdf(data)
    elif ext == ".docx":
        text = _docx(data)
    elif ext == ".xlsx":
        text = _xlsx(data)
    elif ext == ".pptx":
        text = _pptx(data)
    elif ext in IMAGE_EXTENSIONS:
        from ..services import ocr

        text = ocr.image_text(data)
    else:
        text = _text(data)
    text = text.replace("\x00", "")
    if not text.strip():
        raise AppError("DOCUMENT_EMPTY")
    return text
