"""Intelligent page-aware text chunking using LangChain RecursiveCharacterTextSplitter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, logger
from modules.document_loader import LoadedDocument


@dataclass
class TextChunk:
    """A single document chunk retaining source paper and page provenance."""

    chunk_id: str
    doc_id: str
    doc_title: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    char_count: int
    word_count: int
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "char_count": self.char_count,
            "word_count": self.word_count,
            "metadata": self.metadata,
        }


class ResearchPaperChunker:
    """Splits extracted PDF pages into overlapping semantic chunks."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if chunk_size < 100:
            raise ValueError("chunk_size must be at least 100 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
            is_separator_regex=False,
        )

    def chunk_document(self, doc: LoadedDocument) -> List[TextChunk]:
        """Chunk all pages of a LoadedDocument while preserving page provenance."""
        chunks: List[TextChunk] = []
        running_index = 0

        for page in doc.pages:
            raw_parts = self._splitter.split_text(page.text)
            for part in raw_parts:
                cleaned = part.strip()
                if len(cleaned) < 20:
                    continue
                chunk_id = f"{doc.doc_id}_p{page.page_number}_c{running_index}"
                metadata = {
                    "doc_id": doc.doc_id,
                    "doc_title": doc.title,
                    "authors": doc.authors,
                    "filename": doc.filename,
                    "page_number": page.page_number,
                    "chunk_index": running_index,
                    "page_count": doc.page_count,
                }
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        doc_title=doc.title,
                        filename=doc.filename,
                        page_number=page.page_number,
                        chunk_index=running_index,
                        text=cleaned,
                        char_count=len(cleaned),
                        word_count=len(cleaned.split()),
                        metadata=metadata,
                    )
                )
                running_index += 1

        logger.info(
            "Chunked '%s' into %d chunks (size=%d, overlap=%d)",
            doc.title,
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    def chunk_documents(self, docs: List[LoadedDocument]) -> List[TextChunk]:
        """Chunk multiple research papers sequentially."""
        all_chunks: List[TextChunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
