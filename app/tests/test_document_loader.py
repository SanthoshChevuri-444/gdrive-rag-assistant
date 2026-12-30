import pymupdf
import pytest
from docx import Document

from app.processing.document_loader import extract_text


def _create_pdf(path, text_pages):
    doc = pymupdf.open()
    for text in text_pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_extract_valid_pdf(tmp_path):
    pdf_path = tmp_path / "policy.pdf"
    _create_pdf(pdf_path, ["Company refund policy allows returns within 30 days."])

    text = extract_text(pdf_path)
    assert "30 days" in text


def test_extract_empty_pdf_raises(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    _create_pdf(pdf_path, [""])

    with pytest.raises(ValueError, match="No readable text"):
        extract_text(pdf_path)


def test_extract_scanned_pdf_without_text_raises(tmp_path):
    pdf_path = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    # Draw a rectangle to simulate non-text graphical/scanned content.
    page.draw_rect(pymupdf.Rect(50, 50, 200, 200), color=(0, 0, 0))
    doc.save(str(pdf_path))
    doc.close()

    with pytest.raises(ValueError, match="No readable text"):
        extract_text(pdf_path)


def test_extract_corrupted_pdf_raises(tmp_path):
    bad_pdf = tmp_path / "corrupted.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4 corrupted binary garbage")

    with pytest.raises(Exception):
        extract_text(bad_pdf)


def test_extract_docx_with_paragraphs_and_tables(tmp_path):
    docx_path = tmp_path / "compliance.docx"
    doc = Document()
    doc.add_paragraph("Compliance Policy Overview")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Rule"
    table.cell(0, 1).text = "Retention"
    table.cell(1, 0).text = "Audit Logs"
    table.cell(1, 1).text = "7 Years"
    doc.save(str(docx_path))

    text = extract_text(docx_path)
    assert "Compliance Policy Overview" in text
    assert "Audit Logs | 7 Years" in text


def test_extract_txt_and_unsupported_and_missing(tmp_path):
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("SOP: Escalate security incidents within 1 hour.", encoding="utf-8")
    assert "1 hour" in extract_text(txt_path)

    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported document format"):
        extract_text(csv_path)

    with pytest.raises(FileNotFoundError):
        extract_text(tmp_path / "does_not_exist.txt")
