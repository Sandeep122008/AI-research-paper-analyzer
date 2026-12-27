"""Unit tests for PDF validation, extraction, metadata, and page-aware chunking."""

from __future__ import annotations

import pymupdf as fitz
import pytest

from modules.document_loader import (
    PDFValidationError,
    load_pdf_bytes,
    sanitize_filename,
    validate_pdf_bytes,
)
from modules.text_chunker import ResearchPaperChunker


def _make_sample_pdf(pages_text: list[str], title: str = "", author: str = "") -> bytes:
    """Create a real in-memory PDF via PyMuPDF for testing."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 760), text, fontsize=10)
    doc.set_metadata({"title": title, "author": author, "subject": "AI Research"})
    data = doc.tobytes()
    doc.close()
    return data


def test_sanitize_filename_removes_traversal():
    assert sanitize_filename("../../evil/my paper?.pdf") == "my paper_.pdf"


def test_validate_rejects_empty_and_non_pdf():
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes("notes.txt", b"hello")
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes("empty.pdf", b"")
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes("fake.pdf", b"not actually a pdf")


def test_load_pdf_bytes_extracts_metadata_and_pages(tmp_path):
    pdf_bytes = _make_sample_pdf(
        [
            "Attention Is All You Need\nWe propose the Transformer architecture relying on self-attention.",
            "Experiments on WMT 2014 show 28.4 BLEU on English-to-German translation.",
        ],
        title="Attention Is All You Need",
        author="Vaswani et al.",
    )
    loaded = load_pdf_bytes("attention.pdf", pdf_bytes, save_dir=tmp_path, save_to_disk=True)

    assert loaded.title == "Attention Is All You Need"
    assert loaded.authors == "Vaswani et al."
    assert loaded.page_count == 2
    assert len(loaded.pages) == 2
    assert "Transformer" in loaded.pages[0].text
    assert "28.4 BLEU" in loaded.pages[1].text


def test_load_pdf_rejects_blank_scanned_pdf(tmp_path):
    doc = fitz.open()
    doc.new_page()
    blank_bytes = doc.tobytes()
    doc.close()

    with pytest.raises(PDFValidationError, match="No extractable text"):
        load_pdf_bytes("blank.pdf", blank_bytes, save_dir=tmp_path, save_to_disk=False)


def test_chunker_preserves_page_numbers_and_overlap(tmp_path):
    long_p1 = "Self-attention connects all positions with a constant number of operations. " * 18
    long_p2 = "Scaled dot-product attention scales queries and keys by square root of dk. " * 18
    pdf_bytes = _make_sample_pdf([long_p1, long_p2], title="Transformer Paper", author="Authors")
    loaded = load_pdf_bytes("transformer.pdf", pdf_bytes, save_dir=tmp_path, save_to_disk=False)

    chunker = ResearchPaperChunker(chunk_size=350, chunk_overlap=60)
    chunks = chunker.chunk_document(loaded)

    assert len(chunks) >= 4
    p1_chunks = [c for c in chunks if c.page_number == 1]
    p2_chunks = [c for c in chunks if c.page_number == 2]
    assert len(p1_chunks) >= 2
    assert len(p2_chunks) >= 2
    assert all(c.doc_title == "Transformer Paper" for c in chunks)
    assert all(c.char_count <= 400 for c in chunks)


def test_chunker_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        ResearchPaperChunker(chunk_size=200, chunk_overlap=200)
    with pytest.raises(ValueError):
        ResearchPaperChunker(chunk_size=50, chunk_overlap=10)
