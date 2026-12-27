"""Embedding generation using Sentence Transformers with L2 normalization."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from config import DEFAULT_EMBEDDING_MODEL, logger


class EmbeddingManager:
    """Lazy-loading wrapper around SentenceTransformer for dense embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model: %s", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                logger.exception("Failed to load embedding model '%s'", self.model_name)
                raise RuntimeError(
                    f"Unable to load embedding model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode a sequence of texts into float32 numpy embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        cleaned = [t if isinstance(t, str) and t.strip() else " " for t in texts]
        vectors = self.model.encode(
            cleaned,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Encode a single query string into a 2D float32 array (1, dim)."""
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty.")
        return self.embed_texts([query.strip()], batch_size=1, normalize=normalize)

    @staticmethod
    def cosine_similarity_scores(
        query_vec: np.ndarray, doc_vecs: np.ndarray
    ) -> List[float]:
        """Compute cosine similarity between a query vector and document matrix."""
        if query_vec.size == 0 or doc_vecs.size == 0:
            return []
        q = query_vec.reshape(1, -1).astype(np.float32)
        q_norm = np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        d_norm = np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-12
        sims = (doc_vecs / d_norm) @ (q / q_norm).T
        return [float(x) for x in sims.ravel()]
