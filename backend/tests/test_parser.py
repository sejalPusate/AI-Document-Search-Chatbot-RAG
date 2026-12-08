import fitz
import pytest

from app.core.parser import extract_text


def pdf_bytes(texts):
    with fitz.open() as doc:
        for text in texts:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        return doc.tobytes()


def test_pdf_metadata_and_blank_page(tmp_path):
    path = tmp_path / "temporary.pdf"
    path.write_bytes(pdf_bytes(["First page", "", "Third page"]))
    pages = extract_text(path, "application/pdf", "Original Policy.pdf")
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert [p.content for p in pages] == ["First page", "", "Third page"]
    assert all(p.filename == "Original Policy.pdf" for p in pages)


@pytest.mark.parametrize("content", [b"plain text", "\ufeffUnicode policy: caf?".encode()])
def test_txt(tmp_path, content):
    path = tmp_path / "temporary"
    path.write_bytes(content)
    pages = extract_text(path, "text/plain", "Notes.TXT")
    assert len(pages) == 1
    assert pages[0].page_number is None
    assert pages[0].filename == "Notes.TXT"
    assert pages[0].content == content.decode("utf-8-sig")


@pytest.mark.parametrize("filename,content,message", [
    ("empty.pdf", b"", "empty"), ("empty.txt", b"", "empty"),
    ("spaces.txt", b" \n\t", "whitespace"),
    ("bad.pdf", b"not a PDF", "corrupted"),
    ("bad.txt", b"\xff\xfe", "UTF-8"),
    ("binary.txt", b"hello\x00", "binary"),
    ("notes.docx", b"text", "Unsupported"),
])
def test_invalid_documents(tmp_path, filename, content, message):
    path = tmp_path / filename
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        extract_text(path, "application/pdf", filename)


def test_scanned_pdf_without_text(tmp_path):
    path = tmp_path / "scan.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20), False)
        pix.clear_with(255)
        page.insert_image(fitz.Rect(0, 0, 100, 100), pixmap=pix)
        doc.save(path)
    with pytest.raises(ValueError, match="OCR is not implemented"):
        extract_text(path, "application/pdf", "scan.pdf")


def test_blank_pdf(tmp_path):
    path = tmp_path / "blank.pdf"
    path.write_bytes(pdf_bytes([""]))
    with pytest.raises(ValueError, match="no extractable text"):
        extract_text(path, None, "blank.pdf")


def test_encrypted_pdf(tmp_path):
    path = tmp_path / "encrypted.pdf"
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), "Private")
        doc.save(path, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader")
    with pytest.raises(ValueError, match="Password-protected"):
        extract_text(path, None, "encrypted.pdf")


def test_truncated_pdf_is_rejected(tmp_path):
    path = tmp_path / "truncated.pdf"
    path.write_bytes(pdf_bytes(["Policy text"])[:100])
    with pytest.raises(ValueError, match="corrupted"):
        extract_text(path, None, "truncated.pdf")
