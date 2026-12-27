"""Research paper PDF validation, loading, and metadata extraction via PyMuPDF."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf as fitz  # PyMuPDF

from config import ALLOWED_UPLOAD_EXTENSIONS, MAX_UPLOAD_SIZE_MB, UPLOAD_DIR, logger


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails validation or cannot be parsed."""


@dataclass
class PageContent:
    """Extracted text content for a single PDF page."""

    page_number: int
    text: str


@dataclass
class LoadedDocument:
    """Validated and extracted research paper document."""

    doc_id: str
    filename: str
    title: str
    authors: str
    subject: str
    keywords: str
    page_count: int
    char_count: int
    file_size_bytes: int
    file_path: str
    file_hash: str
    pages: List[PageContent] = field(default_factory=list)

    def to_record(self, chunk_size: int, chunk_overlap: int) -> Dict[str, object]:
        """Convert to database document record dict."""
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "title": self.title,
            "authors": self.authors,
            "subject": self.subject,
            "keywords": self.keywords,
            "page_count": self.page_count,
            "chunk_count": 0,
            "char_count": self.char_count,
            "file_size_bytes": self.file_size_bytes,
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }


def sanitize_filename(filename: str) -> str:
    """Sanitize uploaded filename to prevent path traversal and invalid characters."""
    base_name = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base_name).strip()
    return cleaned or f"paper_{uuid.uuid4().hex[:8]}.pdf"


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest for deduplication."""
    return hashlib.sha256(data).hexdigest()


def _clean_extracted_text(text: str) -> str:
    """Normalize PDF text while keeping meaningful paragraph structure."""
    if not text:
        return ""
    text = text.replace("\x00", "")
    # Rejoin hyphenated line breaks common in two-column research papers
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    # Collapse excessive spaces/tabs on a single line
    text = re.sub(r"[ \t]+", " ", text)
    # Preserve paragraph breaks while limiting blank runs
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _infer_title_and_authors(
    metadata: Dict[str, str], first_page_text: str, filename: str
) -> Tuple[str, str]:
    """Use PDF metadata first, falling back to clean heuristics from page 1."""
    raw_title = (metadata.get("title") or "").strip()
    raw_authors = (metadata.get("author") or "").strip()

    # Ignore generic placeholder titles produced by LaTeX/Word converters
    generic_titles = {"untitled", "microsoft word", "document", "latex", "paper"}
    if not raw_title or raw_title.lower() in generic_titles or len(raw_title) < 4:
        lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
        candidate_lines = [
            ln
            for ln in lines[:12]
            if not re.match(r"^(arxiv:|preprint|proceedings|published|copyright|\d+$)", ln, re.I)
            and 6 <= len(ln) <= 180
        ]
        if candidate_lines:
            raw_title = candidate_lines[0]
            if not raw_authors and len(candidate_lines) > 1:
                possible_authors = candidate_lines[1]
                if len(possible_authors) <= 140 and "abstract" not in possible_authors.lower():
                    raw_authors = possible_authors
        else:
            raw_title = Path(filename).stem.replace("_", " ").replace("-", " ").strip()

    return raw_title[:250], (raw_authors or "Unknown")[:300]


def validate_pdf_bytes(filename: str, data: bytes) -> None:
    """Validate file extension, size, emptiness, and PDF magic header."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise PDFValidationError(
            f"Unsupported file type '{ext or 'unknown'}'. Only PDF files are allowed."
        )
    if not data:
        raise PDFValidationError(f"File '{filename}' is empty (0 bytes).")

    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise PDFValidationError(
            f"File '{filename}' exceeds the maximum upload size of {MAX_UPLOAD_SIZE_MB} MB."
        )

    if not data.lstrip()[:1024].startswith(b"%PDF-"):
        raise PDFValidationError(
            f"File '{filename}' does not appear to be a valid PDF document."
        )


def load_pdf_bytes(
    filename: str,
    data: bytes,
    save_dir: Path = UPLOAD_DIR,
    save_to_disk: bool = True,
) -> LoadedDocument:
    """Validate, parse, and extract text & metadata from PDF bytes."""
    safe_name = sanitize_filename(filename)
    validate_pdf_bytes(safe_name, data)
    file_hash = compute_sha256(data)

    try:
        pdf_doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        logger.exception("Failed to open PDF '%s'", safe_name)
        raise PDFValidationError(
            f"File '{safe_name}' is corrupted or unreadable: {exc}"
        ) from exc

    try:
        if pdf_doc.is_encrypted:
            raise PDFValidationError(
                f"File '{safe_name}' is password-protected. Please upload an unlocked PDF."
            )

        page_count = len(pdf_doc)
        if page_count == 0:
            raise PDFValidationError(f"File '{safe_name}' contains 0 pages.")

        pages: List[PageContent] = []
        total_chars = 0
        for idx, page in enumerate(pdf_doc, start=1):
            raw_text = page.get_text("text") or ""
            cleaned = _clean_extracted_text(raw_text)
            if cleaned:
                pages.append(PageContent(page_number=idx, text=cleaned))
                total_chars += len(cleaned)

        if total_chars == 0:
            raise PDFValidationError(
                f"No extractable text found in '{safe_name}'. It may be a scanned/image-only PDF."
            )

        metadata = pdf_doc.metadata or {}
        first_page_text = pages[0].text if pages else ""
        title, authors = _infer_title_and_authors(metadata, first_page_text, safe_name)
        subject = (metadata.get("subject") or "").strip()
        keywords = (metadata.get("keywords") or "").strip()
    finally:
        pdf_doc.close()

    doc_id = f"doc_{file_hash[:12]}"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    saved_path = save_dir / f"{doc_id}_{safe_name}"

    if save_to_disk:
        saved_path.write_bytes(data)

    logger.info(
        "Loaded PDF '%s' | title='%s' | pages=%d | chars=%d",
        safe_name,
        title,
        page_count,
        total_chars,
    )

    return LoadedDocument(
        doc_id=doc_id,
        filename=safe_name,
        title=title,
        authors=authors,
        subject=subject,
        keywords=keywords,
        page_count=page_count,
        char_count=total_chars,
        file_size_bytes=len(data),
        file_path=str(saved_path),
        file_hash=file_hash,
        pages=pages,
    )


def load_pdf_file(path: Path | str, save_to_disk: bool = False) -> LoadedDocument:
    """Load and validate a PDF from a local filesystem path."""
    file_path = Path(path)
    if not file_path.exists():
        raise PDFValidationError(f"PDF file not found: {file_path}")
    data = file_path.read_bytes()
    doc = load_pdf_bytes(file_path.name, data, save_dir=file_path.parent, save_to_disk=save_to_disk)
    if not save_to_disk:
        doc.file_path = str(file_path.resolve())
    return doc
