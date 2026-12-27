"""Unit tests for BM25, FAISS vector store (mocked embedder), RRF fusion, citations, and reranker."""

from __future__ import annotations

import numpy as np

from modules.bm25_retriever import BM25Retriever, tokenize_scientific_text
from modules.citation_manager import CitationManager
from modules.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from modules.reranker import CrossEncoderReranker
from modules.vector_store import FAISSVectorStore


def _sample_chunks():
    return [
        {
            "chunk_id": "c1",
            "doc_id": "d1",
            "doc_title": "Attention Is All You Need",
            "filename": "attention.pdf",
            "page_number": 3,
            "chunk_index": 0,
            "text": "Scaled dot-product attention computes softmax(Q K^T / sqrt(d_k)) V without recurrence.",
        },
        {
            "chunk_id": "c2",
            "doc_id": "d1",
            "doc_title": "Attention Is All You Need",
            "filename": "attention.pdf",
            "page_number": 5,
            "chunk_index": 1,
            "text": "The Transformer model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task.",
        },
        {
            "chunk_id": "c3",
            "doc_id": "d2",
            "doc_title": "RAG Survey",
            "filename": "rag_survey.pdf",
            "page_number": 2,
            "chunk_index": 0,
            "text": "Hybrid RAG fuses BM25 sparse keyword search and dense vector embeddings using Reciprocal Rank Fusion (RRF).",
        },
        {
            "chunk_id": "c4",
            "doc_id": "d2",
            "doc_title": "RAG Survey",
            "filename": "rag_survey.pdf",
            "page_number": 7,
            "chunk_index": 1,
            "text": "Cross-encoder rerankers jointly attend to query-passage pairs for stronger final ranking precision.",
        },
    ]


class _FakeEmbeddingManager:
    """Deterministic bag-of-keywords unit-norm embedder for fast offline unit tests."""

    model_name = "fake-unit-test-embedder"
    vocab = ["attention", "transformer", "bleu", "rag", "bm25", "rrf", "reranker", "cross"]

    def _encode_one(self, text: str) -> np.ndarray:
        t = text.lower()
        vec = np.array([1.0 if w in t else 0.0 for w in self.vocab], dtype=np.float32)
        if np.linalg.norm(vec) == 0:
            vec[0] = 0.01
        return vec / np.linalg.norm(vec)

    def embed_texts(self, texts, batch_size=32, normalize=True):
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query, normalize=True):
        return self._encode_one(query).reshape(1, -1)


def test_scientific_tokenizer_preserves_hyphen_compounds():
    tokens = tokenize_scientific_text("Cross-encoder reranking with WMT-2014 BLEU score of 28.4")
    assert "cross-encoder" in tokens
    assert "cross" in tokens
    assert "encoder" in tokens
    assert "bleu" in tokens


def test_bm25_exact_keyword_ranking():
    bm25 = BM25Retriever()
    bm25.build_index(_sample_chunks())
    results, latency = bm25.search("28.4 BLEU WMT 2014", top_k=2)

    assert latency >= 0.0
    assert len(results) >= 1
    assert results[0]["chunk_id"] == "c2"


def test_rrf_deduplicates_and_rewards_dual_agreement():
    dense = [
        {"chunk_id": "c1", "text": "a", "dense_score": 0.9},
        {"chunk_id": "c3", "text": "b", "dense_score": 0.8},
    ]
    bm25 = [
        {"chunk_id": "c3", "text": "b", "bm25_score": 4.2},
        {"chunk_id": "c2", "text": "c", "bm25_score": 3.0},
    ]
    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60, top_k=5)

    ids = [f["chunk_id"] for f in fused]
    assert len(ids) == len(set(ids)) == 3
    assert ids[0] == "c3"  # Ranked in both lists -> highest combined RRF score
    assert fused[0]["matched_by"] == ["bm25", "dense"]


def test_faiss_and_hybrid_retriever_end_to_end(tmp_path):
    embedder = _FakeEmbeddingManager()
    vs = FAISSVectorStore(embedder, index_dir=tmp_path)
    chunks = _sample_chunks()
    assert vs.rebuild(chunks) == 4

    bm25 = BM25Retriever()
    bm25.build_index(chunks)

    hybrid = HybridRetriever(vs, bm25, rrf_k=60)
    fused, debug = hybrid.retrieve_hybrid("BM25 Reciprocal Rank Fusion RAG", hybrid_top_k=4)
    assert debug["dense_count"] > 0
    assert debug["bm25_count"] > 0
    assert fused[0]["chunk_id"] == "c3"

    # Persistence check: reload from disk
    vs_reloaded = FAISSVectorStore(embedder, index_dir=tmp_path)
    assert vs_reloaded.is_ready
    assert len(vs_reloaded.chunks) == 4

    # Document scoping filter
    scoped, _ = vs_reloaded.search("attention", top_k=5, doc_ids=["d1"])
    assert all(r["doc_id"] == "d1" for r in scoped)


def test_cross_encoder_reranker_rank_delta():
    class _DummyModel:
        def predict(self, pairs, show_progress_bar=False):
            return [0.95 if "cross-encoder" in text.lower() else 0.1 for _, text in pairs]

    reranker = CrossEncoderReranker()
    reranker._model = _DummyModel()
    chunks = _sample_chunks()
    for i, c in enumerate(chunks, start=1):
        c["initial_rank"] = i

    reranked, _ = reranker.rerank("How do cross-encoders work?", chunks, top_k=2)
    assert reranked[0]["chunk_id"] == "c4"
    assert reranked[0]["reranked_rank"] == 1
    assert reranked[0]["rank_delta"] == 3


def test_citation_manager_formats_and_extracts_sources():
    context, citations = CitationManager.build_context_and_citations(_sample_chunks()[:2])
    assert "[Source 1]" in context
    assert "[Source 2]" in context
    assert len(citations) == 2

    cited = CitationManager.extract_cited_sources(
        "The Transformer uses scaled dot-product attention [Source 1].", citations
    )
    assert len(cited) == 1
    assert cited[0]["source_num"] == 1
