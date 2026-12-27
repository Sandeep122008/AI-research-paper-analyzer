"""Cross-Encoder reranking module using Sentence Transformers."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

from config import DEFAULT_RERANK_TOP_K, DEFAULT_RERANKER_MODEL, logger


class CrossEncoderReranker:
    """Reranks candidate document chunks using a Cross-Encoder relevance model."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                logger.info("Loading Cross-Encoder reranker: %s", self.model_name)
                self._model = CrossEncoder(self.model_name)
            except Exception as exc:
                logger.exception("Failed to load Cross-Encoder '%s'", self.model_name)
                raise RuntimeError(
                    f"Unable to load Cross-Encoder model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        top_k: int = DEFAULT_RERANK_TOP_K,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Score and rerank retrieved chunks for query relevance.

        Preserves `initial_rank`, adds `rerank_score`, `reranked_rank`, and `rank_delta`.
        Returns (reranked_chunks, latency_ms).
        """
        start = time.perf_counter()
        if not query or not chunks:
            return [], (time.perf_counter() - start) * 1000.0

        pairs = [(query, c.get("text", "")) for c in chunks]
        scores = self.model.predict(pairs, show_progress_bar=False)

        scored_chunks: List[Dict[str, Any]] = []
        for idx, (chunk, score) in enumerate(zip(chunks, scores), start=1):
            item = dict(chunk)
            item.setdefault("initial_rank", idx)
            item["rerank_score"] = float(score)
            item["score"] = float(score)
            scored_chunks.append(item)

        scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

        output: List[Dict[str, Any]] = []
        for new_rank, item in enumerate(scored_chunks[:top_k], start=1):
            item["reranked_rank"] = new_rank
            item["rank_delta"] = int(item["initial_rank"]) - new_rank
            output.append(item)

        latency_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "Reranked %d -> %d chunks in %.1f ms", len(chunks), len(output), latency_ms
        )
        return output, latency_ms
