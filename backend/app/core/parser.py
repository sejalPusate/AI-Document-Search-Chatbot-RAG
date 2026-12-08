"""PDF/TXT extraction with original filenames and 1-based PDF page metadata."""

from pathlib import Path

import fitz  # PyMuPDF

from app.models.documents import DocumentPage


def extract_text_from_pdf(file_path: Path, filename: str | None = None) -> list[DocumentPage]:
    """Extract each page independently; OCR and encrypted PDFs are unsupported."""
    filename = filename if filename is not None else file_path.name
    try:
        with fitz.open(file_path) as doc:
            if not doc.is_pdf or doc.is_repaired:
                raise ValueError("Invalid or corrupted PDF document.")
            if doc.needs_pass:
                raise ValueError("Password-protected PDFs are not supported.")
            pages = [
                DocumentPage(page.get_text().strip(), filename, index)
                for index, page in enumerate(doc, start=1)
            ]
    except (fitz.FileDataError, RuntimeError) as exc:
        raise ValueError("Invalid or corrupted PDF document.") from exc
    if not any(page.content for page in pages):
        raise ValueError(
            "PDF contains no extractable text. Scanned/image-only or blank PDFs "
            "are not supported; OCR is not implemented."
        )
    return pages


def extract_text_from_txt(file_path: Path, filename: str | None = None) -> list[DocumentPage]:
    """Read UTF-8 text (optional BOM); reject invalid encoding and binary NULs."""
    try:
        text = file_path.read_text(encoding="utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise ValueError("TXT document must contain valid UTF-8 text.") from exc
    if "\x00" in text:
        raise ValueError("TXT document contains binary data (NUL characters).")
    if not text:
        raise ValueError("Document is empty or contains only whitespace.")
    return [DocumentPage(text, filename if filename is not None else file_path.name, None)]


def extract_text(
    file_path: Path, content_type: str | None, filename: str
) -> list[DocumentPage]:
    """Select by original filename, never by an untrusted MIME override."""
    path = Path(file_path)
    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".txt"):
        raise ValueError("Unsupported file type. Only PDF and TXT files are allowed.")
    if path.stat().st_size == 0:
        raise ValueError("Document is empty.")
    if suffix == ".pdf":
        return extract_text_from_pdf(path, filename)
    return extract_text_from_txt(path, filename)
