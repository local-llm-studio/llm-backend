"""Excel and PowerPoint text (PHASE12.md item 91)."""

import io
import zipfile

import pytest

from app.errors import AppError
from app.rag import parse
from app.services import attachments

SS_NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
R_NS = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
A_NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'


def office(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


def xlsx() -> bytes:
    return office(
        {
            "xl/workbook.xml": f"<workbook {SS_NS} {R_NS}><sheets>"
            '<sheet name="ລາຄາ" sheetId="1" r:id="rId1"/><sheet name="Empty" sheetId="2" r:id="rId2"/>'
            "</sheets></workbook>",
            "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet7.xml"/>'
            '<Relationship Id="rId2" Target="/xl/worksheets/sheet2.xml"/></Relationships>',
            "xl/sharedStrings.xml": f"<sst {SS_NS}><si><t>Card</t></si><si><t>Price, $</t></si>"
            "<si><r><t>RTX </t></r><r><t>5070</t></r></si></sst>",
            # A1 B1 / A2 B2, a gap at B3 and a boolean in C3
            "xl/worksheets/sheet7.xml": f"<worksheet {SS_NS}><sheetData>"
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>549</v></c></row>'
            '<row r="3"><c r="A3" t="inlineStr"><is><t>Ti</t></is></c><c r="C3" t="b"><v>1</v></c></row>'
            "</sheetData></worksheet>",
            "xl/worksheets/sheet2.xml": f"<worksheet {SS_NS}><sheetData/></worksheet>",
        }
    )


def pptx() -> bytes:
    p_ns = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
    slide = f"<p:sld {p_ns} {A_NS}><a:p><a:r><a:t>{{}}</a:t></a:r></a:p></p:sld>"
    return office(
        {
            "ppt/slides/slide10.xml": slide.format("Last"),
            "ppt/slides/slide2.xml": slide.format("ແຜນງານ"),
            "ppt/slides/slide1.xml": slide.format("Title"),
            "ppt/slides/_rels/slide1.xml.rels": "<x/>",
        }
    )


def test_sheets_become_csv_like_text_with_their_names():
    text = parse._xlsx(xlsx())
    assert text.startswith('## Sheet: ລາຄາ\nCard,"Price, $"\nRTX 5070,549\nTi,,TRUE')
    assert "## Sheet: Empty" in text


def test_slides_come_in_slide_order():
    text = parse._pptx(pptx())
    assert text == "## Slide 1\nTitle\n\n## Slide 2\nແຜນງານ\n\n## Slide 3\nLast"


def test_attachments_and_knowledge_accept_both():
    assert attachments.classify("prices.xlsx", xlsx())[0] == "document"
    assert "RTX 5070" in attachments.extract(".xlsx", xlsx())
    assert "ແຜນງານ" in parse.extract_text("plan.pptx", pptx())


def test_big_or_broken_files_are_refused(monkeypatch):
    monkeypatch.setattr(parse, "MAX_PART_BYTES", 100)
    with pytest.raises(AppError) as e:
        parse._xlsx(xlsx())
    assert e.value.code == "FILE_TOO_LARGE"
    with pytest.raises(AppError) as e:
        parse._pptx(b"not a zip")
    assert e.value.code == "FILE_UNREADABLE"
    with pytest.raises(AppError):
        parse._xlsx(office({"xl/workbook.xml": "<workbook><unclosed></workbook>"}))
