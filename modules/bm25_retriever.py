"""BM25 keyword-based sparse retrieval module."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from config import logger

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "are", "from", "was", "were",
    "have", "has", "had", "not", "but", "can", "into", "its", "their", "our",
    "also", "more", "than", "then", "such", "when", "where", "which", "who",
    "while", "about", "between", "through", "using", "used", "use", "been",
    "being", "each", "over", "under", "both", "very", "most", "some", "any",
    "all", "one", "two", "three", "may", "might", "will", "would", "could",
    "should", "does", "did", "what", "how", "why",
}


def tokenize_scientific_text(text: str) -> List[str]:
    """Tokenize research paper text while preserving acronyms, hyphens, and metrics."""
    if not text:
        return []
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*", text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        # Also split hyphenated compounds so sub-terms match (e.g., "cross-encoder")
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) > 1 and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


class BM25Retriever:
    """In-memory BM25Okapi retriever over document chunks."""

    def __init__(self) -> None:
        self.chunks: List[Dict[str, Any]] = []
        self._bm25: Optional[BM25Okapi] = None

    @property
    def is_ready(self) -> bool:
        return self._bm25 is not None and len(self.chunks) > 0

    def build_index(self, chunks: List[Dict[str, Any]]) -> int:
        """Tokenize and index all document chunks for BM25 keyword retrieval."""
        if not chunks:
            self.chunks = []
            self._bm25 = None
            return 0

        self.chunks = list(chunks)
        corpus = [tokenize_scientific_text(c.get("text", "")) for c in self.chunks]
        # Avoid empty-doc edge cases in BM25Okapi
        corpus = [tokens if tokens else ["_empty_"] for tokens in corpus]
        self._bm25 = BM25Okapi(corpus)
        logger.info("Built BM25 index over %d chunks", len(self.chunks))
        return len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_ids: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Return top-k keyword-matched chunks sorted by BM25 score and latency in ms."""
        start = time.perf_counter()
        if not query or not query.strip() or not self.is_ready:
            return [], (time.perf_counter() - start) * 1000.0

        query_tokens = tokenize_scientific_text(query)
        if not query_tokens:
            return [], (time.perf_counter() - start) * 1000.0

        scores = self._bm25.get_scores(query_tokens)
        doc_filter = set(doc_ids) if doc_ids else None

        ranked_indices = sorted(
            range(len(scores)), key=lambda i: float(scores[i]), reverse=True
        )

        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            raw_score = float(scores[idx])
            if raw_score <= 0.0:
                continue
            chunk = dict(self.chunks[idx])
            if doc_filter and chunk.get("doc_id") not in doc_filter:
                continue
            chunk["bm25_score"] = raw_score
            chunk["score"] = raw_score
            chunk["bm25_rank"] = len(results) + 1
            chunk["retrieval_source"] = "bm25"
            results.append(chunk)
            if len(results) >= top_k:
                break

        latency_ms = (time.perf_counter() - start) * 1000.0
        return results, latency_ms
