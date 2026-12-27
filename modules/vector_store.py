"""Persistent FAISS vector store for dense semantic retrieval."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from config import INDEX_DIR, logger
from modules.embedding_manager import EmbeddingManager


class FAISSVectorStore:
    """Manages a normalized FAISS inner-product index (cosine similarity) + metadata."""

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        index_dir: Path | str = INDEX_DIR,
    ) -> None:
        self.embedding_manager = embedding_manager
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "papers.faiss"
        self.meta_path = self.index_dir / "papers_meta.json"

        self.index: Optional[faiss.Index] = None
        self.chunks: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists() and self.meta_path.exists():
            try:
                loaded_index = faiss.read_index(str(self.index_path))
                loaded_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                stored_model = loaded_meta.get("embedding_model")
                chunks = loaded_meta.get("chunks", [])
                if (
                    stored_model == self.embedding_manager.model_name
                    and loaded_index.ntotal == len(chunks)
                ):
                    self.index = loaded_index
                    self.chunks = chunks
                    logger.info(
                        "Loaded FAISS index with %d chunks (%s)",
                        len(chunks),
                        stored_model,
                    )
                else:
                    logger.warning(
                        "FAISS index metadata mismatch; index will be rebuilt on demand."
                    )
            except Exception as exc:
                logger.warning("Failed to load existing FAISS index: %s", exc)
                self.index = None
                self.chunks = []

    def _save(self) -> None:
        if self.index is None:
            if self.index_path.exists():
                self.index_path.unlink()
            if self.meta_path.exists():
                self.meta_path.unlink()
            return

        faiss.write_index(self.index, str(self.index_path))
        payload = {
            "embedding_model": self.embedding_manager.model_name,
            "count": len(self.chunks),
            "chunks": self.chunks,
        }
        self.meta_path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    @property
    def is_ready(self) -> bool:
        return self.index is not None and self.index.ntotal > 0 and len(self.chunks) > 0

    def rebuild(self, chunks: List[Dict[str, Any]]) -> int:
        """Rebuild the entire FAISS index from the provided chunk dicts."""
        if not chunks:
            self.index = None
            self.chunks = []
            self._save()
            return 0

        texts = [c["text"] for c in chunks]
        vectors = self.embedding_manager.embed_texts(texts, normalize=True)
        if vectors.size == 0:
            self.index = None
            self.chunks = []
            self._save()
            return 0

        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))

        self.index = index
        self.chunks = list(chunks)
        self._save()
        logger.info("Rebuilt FAISS index: %d vectors, dim=%d", len(chunks), dim)
        return len(chunks)

    def add_chunks(self, new_chunks: List[Dict[str, Any]]) -> int:
        """Incrementally append new unique chunks to the FAISS index."""
        if not new_chunks:
            return len(self.chunks)

        existing_ids = {c["chunk_id"] for c in self.chunks}
        filtered = [c for c in new_chunks if c["chunk_id"] not in existing_ids]
        if not filtered:
            return len(self.chunks)

        vectors = self.embedding_manager.embed_texts(
            [c["text"] for c in filtered], normalize=True
        )
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)

        if self.index is None or self.index.d != vectors.shape[1]:
            if self.chunks:
                # Dimension changed — rebuild all chunks cleanly
                return self.rebuild(self.chunks + filtered)
            self.index = faiss.IndexFlatIP(vectors.shape[1])

        self.index.add(vectors)
        self.chunks.extend(filtered)
        self._save()
        logger.info(
            "Added %d chunks to FAISS index (total=%d)", len(filtered), len(self.chunks)
        )
        return len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_ids: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Search for the most semantically similar chunks. Returns (results, latency_ms)."""
        start = time.perf_counter()
        if not query or not query.strip() or not self.is_ready:
            return [], (time.perf_counter() - start) * 1000.0

        query_vec = self.embedding_manager.embed_query(query, normalize=True)
        query_vec = np.ascontiguousarray(query_vec, dtype=np.float32)

        doc_filter = set(doc_ids) if doc_ids else None
        fetch_k = min(
            self.index.ntotal,
            max(top_k * 4, 40) if doc_filter else top_k,
        )
        scores, indices = self.index.search(query_vec, fetch_k)

        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = dict(self.chunks[idx])
            if doc_filter and chunk.get("doc_id") not in doc_filter:
                continue
            chunk["dense_score"] = float(score)
            chunk["score"] = float(score)
            chunk["dense_rank"] = len(results) + 1
            chunk["retrieval_source"] = "dense"
            results.append(chunk)
            if len(results) >= top_k:
                break

        latency_ms = (time.perf_counter() - start) * 1000.0
        return results, latency_ms
