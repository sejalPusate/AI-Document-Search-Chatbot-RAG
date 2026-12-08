"""Document text extraction for PDF and TXT files."""

from pathlib import Path

import fitz  # PyMuPDF


def extract_text_from_pdf(file_path: Path) -> str:
    """Extract raw text from a PDF file using PyMuPDF."""
    text_parts: list[str] = []
    doc = fitz.open(file_path)
    try:
        for page in doc:
            text_parts.append(page.get_text())
    finally:
        doc.close()
    return "\n".join(text_parts).strip()


def extract_text_from_txt(file_path: Path) -> str:
    """Extract text from a plain TXT file."""
    return file_path.read_text(encoding="utf-8", errors="replace").strip()


def extract_text(file_path: Path, content_type: str | None, filename: str) -> str:
    """
    Extract text from a file based on extension or content type.
    Supports PDF and TXT.
    """
    path = Path(file_path)
    suffix = path.suffix.lower() if path.suffix else ""
    if content_type:
        content_type = content_type.lower()

    if suffix == ".pdf" or "pdf" in (content_type or ""):
        return extract_text_from_pdf(path)
    if suffix == ".txt" or "text/plain" in (content_type or ""):
        return extract_text_from_txt(path)

    raise ValueError(
        f"Unsupported file type: {filename}. Use PDF or TXT."
    )
