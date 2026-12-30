from pathlib import Path

import pymupdf
from docx import Document


def extract_text_from_pdf(file_path):
    """
    Extracts text from a PDF document.
    """

    pdf_document = pymupdf.open(file_path)

    try:
        extracted_text = []

        for page in pdf_document:
            page_text = page.get_text()
            if page_text:
                extracted_text.append(page_text)

        return "\n".join(extracted_text)
    finally:
        pdf_document.close()


def extract_text_from_docx(file_path):
    """
    Extracts text from a DOCX document, including paragraphs and tables.
    """

    document = Document(file_path)

    extracted_text = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            extracted_text.append(paragraph.text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                extracted_text.append(" | ".join(cells))

    return "\n".join(extracted_text)


def extract_text_from_txt(file_path):
    """
    Extracts text from a TXT document.
    """

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="replace",
    ) as file:
        return file.read()


def extract_text(file_path):
    """
    Identifies the file format and extracts its text.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif extension == ".docx":
        text = extract_text_from_docx(file_path)
    elif extension == ".txt":
        text = extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported document format: {extension}")

    if not text.strip():
        raise ValueError(f"No readable text found in document: {file_path.name}")

    return text
