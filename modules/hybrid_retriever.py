"""Hybrid RAG retrieval combining dense FAISS vectors + BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from config import (
    DEFAULT_DENSE_TOP_K,
    DEFAULT_HYBRID_TOP_K,
    DEFAULT_RRF_K,
    DEFAULT_SPARSE_TOP_K,
)
from modules.bm25_retriever import BM25Retriever
from modules.vector_store import FAISSVectorStore


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int = DEFAULT_HYBRID_TOP_K,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> List[Dict[str, Any]]:
    """Fuse dense and sparse ranked lists using Reciprocal Rank Fusion (RRF).

    score(d) = dense_weight / (k + dense_rank) + bm25_weight / (k + bm25_rank)
    Deduplicates results strictly by chunk_id while retaining per-retriever provenance.
    """
    fused: Dict[str, Dict[str, Any]] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        entry = fused.setdefault(cid, dict(item))
        entry["dense_rank"] = rank
        entry["dense_score"] = item.get("dense_score", item.get("score"))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (dense_weight / (rrf_k + rank))
        sources = set(entry.get("matched_by", []))
        sources.add("dense")
        entry["matched_by"] = sorted(sources)

    for rank, item in enumerate(bm25_results, start=1):
        cid = item["chunk_id"]
        if cid not in fused:
            fused[cid] = dict(item)
        entry = fused[cid]
        entry["bm25_rank"] = rank
        entry["bm25_score"] = item.get("bm25_score", item.get("score"))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (bm25_weight / (rrf_k + rank))
        sources = set(entry.get("matched_by", []))
        sources.add("bm25")
        entry["matched_by"] = sorted(sources)

    ranked = sorted(
        fused.values(),
        key=lambda x: (
            x.get("rrf_score", 0.0),
            x.get("dense_score") or -1e9,
            x.get("bm25_score") or -1e9,
        ),
        reverse=True,
    )

    output: List[Dict[str, Any]] = []
    for idx, item in enumerate(ranked[:top_k], start=1):
        item["initial_rank"] = idx
        item["score"] = float(item.get("rrf_score", 0.0))
        item["retrieval_source"] = "+".join(item.get("matched_by", []))
        output.append(item)

    return output


class HybridRetriever:
    """Orchestrates Dense, BM25, and RRF Hybrid retrieval."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        bm25_retriever: BM25Retriever,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def retrieve_dense(
        self,
        query: str,
        top_k: int = DEFAULT_DENSE_TOP_K,
        doc_ids: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        results, latency = self.vector_store.search(query, top_k=top_k, doc_ids=doc_ids)
        for idx, r in enumerate(results, start=1):
            r["initial_rank"] = idx
        return results, latency

    def retrieve_bm25(
        self,
        query: str,
        top_k: int = DEFAULT_SPARSE_TOP_K,
        doc_ids: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        results, latency = self.bm25_retriever.search(query, top_k=top_k, doc_ids=doc_ids)
        for idx, r in enumerate(results, start=1):
            r["initial_rank"] = idx
        return results, latency

    def retrieve_hybrid(
        self,
        query: str,
        dense_top_k: int = DEFAULT_DENSE_TOP_K,
        sparse_top_k: int = DEFAULT_SPARSE_TOP_K,
        hybrid_top_k: int = DEFAULT_HYBRID_TOP_K,
        rrf_k: Optional[int] = None,
        doc_ids: Optional[List[str]] = None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run dense + BM25 and fuse with RRF. Returns (fused_chunks, debug_info)."""
        start = time.perf_counter()
        dense_res, dense_ms = self.vector_store.search(
            query, top_k=dense_top_k, doc_ids=doc_ids
        )
        bm25_res, bm25_ms = self.bm25_retriever.search(
            query, top_k=sparse_top_k, doc_ids=doc_ids
        )
        fused = reciprocal_rank_fusion(
            dense_results=dense_res,
            bm25_results=bm25_res,
            rrf_k=rrf_k if rrf_k is not None else self.rrf_k,
            top_k=hybrid_top_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
        )
        total_ms = (time.perf_counter() - start) * 1000.0
        debug = {
            "dense_count": len(dense_res),
            "bm25_count": len(bm25_res),
            "fused_count": len(fused),
            "dense_latency_ms": dense_ms,
            "bm25_latency_ms": bm25_ms,
            "total_latency_ms": total_ms,
            "dense_ids": [r["chunk_id"] for r in dense_res],
            "bm25_ids": [r["chunk_id"] for r in bm25_res],
            "overlap_count": len(
                {r["chunk_id"] for r in dense_res} & {r["chunk_id"] for r in bm25_res}
            ),
        }
        return fused, debug
