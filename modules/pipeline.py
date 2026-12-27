"""Unified RAG pipeline orchestrator tying storage, indexing, retrieval, reranking, and LLM."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from config import AppSettings, logger
from database.storage import AppStorage
from modules.bm25_retriever import BM25Retriever
from modules.document_loader import LoadedDocument, load_pdf_bytes
from modules.embedding_manager import EmbeddingManager
from modules.hybrid_retriever import HybridRetriever
from modules.llm_generator import GeminiGenerator
from modules.paper_analyzer import ANALYSIS_TASKS, PaperAnalyzer
from modules.reranker import CrossEncoderReranker
from modules.text_chunker import ResearchPaperChunker


class RAGPipeline:
    """High-level coordinator for the entire AI Research Paper Analyzer backend."""

    def __init__(self, settings: Optional[AppSettings] = None) -> None:
        self.storage = AppStorage()
        self.settings = self._load_merged_settings(settings)

        self.embedding_manager = EmbeddingManager(self.settings.embedding_model)
        self.vector_store = FAISSVectorStoreWrapper(self.embedding_manager)
        self.bm25_retriever = BM25Retriever()
        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store.store,
            bm25_retriever=self.bm25_retriever,
            rrf_k=self.settings.rrf_k,
        )
        self.reranker = CrossEncoderReranker(self.settings.reranker_model)
        self.llm = GeminiGenerator(
            model_name=self.settings.gemini_model,
            max_output_tokens=self.settings.max_output_tokens,
        )
        self.analyzer = PaperAnalyzer(self.llm)

        # Hydrate BM25 from SQLite immediately (fast, offline, no model load)
        all_chunks = self.storage.list_chunks()
        if all_chunks:
            self.bm25_retriever.build_index(all_chunks)

    def _load_merged_settings(self, override: Optional[AppSettings]) -> AppSettings:
        base = override or AppSettings()
        persisted = self.storage.load_settings()
        for key, value in persisted.items():
            if hasattr(base, key) and key != "available_models":
                setattr(base, key, value)
        return base

    def update_settings(self, updates: Dict[str, Any], api_key: Optional[str] = None) -> None:
        """Apply and persist runtime settings (never persists API keys to SQLite)."""
        embedding_changed = (
            "embedding_model" in updates
            and updates["embedding_model"] != self.settings.embedding_model
        )
        reranker_changed = (
            "reranker_model" in updates
            and updates["reranker_model"] != self.settings.reranker_model
        )

        for key, val in updates.items():
            if hasattr(self.settings, key) and key != "available_models":
                setattr(self.settings, key, val)

        self.storage.save_settings(
            {
                k: v
                for k, v in updates.items()
                if k in self.settings.__dict__ and k != "available_models"
            }
        )

        self.hybrid_retriever.rrf_k = self.settings.rrf_k
        self.llm.model_name = self.settings.gemini_model
        self.llm.max_output_tokens = self.settings.max_output_tokens
        if api_key is not None:
            self.llm.reset_client(api_key=api_key)

        if embedding_changed:
            self.embedding_manager = EmbeddingManager(self.settings.embedding_model)
            self.vector_store = FAISSVectorStoreWrapper(self.embedding_manager)
            self.hybrid_retriever.vector_store = self.vector_store.store

        if reranker_changed:
            self.reranker = CrossEncoderReranker(self.settings.reranker_model)

    def ingest_pdf(
        self,
        filename: str,
        data: bytes,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        force_reprocess: bool = False,
    ) -> Dict[str, Any]:
        """Validate, extract, chunk, persist, and index a single uploaded PDF."""
        c_size = int(chunk_size or self.settings.chunk_size)
        c_overlap = int(chunk_overlap or self.settings.chunk_overlap)

        doc: LoadedDocument = load_pdf_bytes(filename=filename, data=data)
        existing = self.storage.get_document_by_hash(doc.file_hash)
        if existing and not force_reprocess:
            return {
                "status": "duplicate",
                "document": existing,
                "chunks_created": existing.get("chunk_count", 0),
                "message": f"'{doc.title}' is already in the library.",
            }

        chunker = ResearchPaperChunker(chunk_size=c_size, chunk_overlap=c_overlap)
        chunk_objs = chunker.chunk_document(doc)
        chunk_dicts = [c.to_dict() for c in chunk_objs]

        record = doc.to_record(chunk_size=c_size, chunk_overlap=c_overlap)
        record["chunk_count"] = len(chunk_dicts)
        self.storage.upsert_document(record)
        self.storage.replace_document_chunks(doc.doc_id, chunk_dicts)

        # Rebuild BM25 index (fast)
        all_chunks = self.storage.list_chunks()
        self.bm25_retriever.build_index(all_chunks)

        # Update FAISS vector index
        index_warning = None
        try:
            if existing and force_reprocess:
                self.vector_store.store.rebuild(all_chunks)
            else:
                self.vector_store.store.add_chunks(chunk_dicts)
        except Exception as exc:
            logger.exception("Vector indexing failed for '%s'", doc.title)
            index_warning = str(exc)

        self.storage.log_activity(
            "paper_uploaded",
            f"Uploaded & processed '{doc.title}' ({doc.page_count} pages, {len(chunk_dicts)} chunks)",
            {"doc_id": doc.doc_id, "filename": doc.filename},
        )

        return {
            "status": "ok",
            "document": record,
            "chunks_created": len(chunk_dicts),
            "index_warning": index_warning,
            "message": f"Processed '{doc.title}' into {len(chunk_dicts)} chunks.",
        }

    def delete_document(self, doc_id: str) -> bool:
        """Delete document, its chunks, and rebuild BM25 + FAISS indexes."""
        removed = self.storage.delete_document(doc_id)
        if not removed:
            return False

        # Remove stored PDF file if present
        from pathlib import Path

        try:
            p = Path(removed.get("file_path", ""))
            if p.exists():
                p.unlink()
        except OSError:
            pass

        all_chunks = self.storage.list_chunks()
        self.bm25_retriever.build_index(all_chunks)
        try:
            self.vector_store.store.rebuild(all_chunks)
        except Exception as exc:
            logger.warning("FAISS rebuild after delete failed: %s", exc)
        return True

    def rebuild_indexes(self) -> Dict[str, Any]:
        """Rebuild both BM25 and FAISS indexes from all stored chunks."""
        all_chunks = self.storage.list_chunks()
        bm25_count = self.bm25_retriever.build_index(all_chunks)
        faiss_count = self.vector_store.store.rebuild(all_chunks)
        self.storage.log_activity(
            "indexes_rebuilt",
            f"Rebuilt BM25 ({bm25_count}) and FAISS ({faiss_count}) indexes",
        )
        return {"bm25_count": bm25_count, "faiss_count": faiss_count}

    def retrieve(
        self,
        query: str,
        method: Optional[str] = None,
        dense_top_k: Optional[int] = None,
        sparse_top_k: Optional[int] = None,
        hybrid_top_k: Optional[int] = None,
        rerank_top_k: Optional[int] = None,
        rrf_k: Optional[int] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute one of the 4 retrieval strategies and return results + diagnostics."""
        chosen = method or self.settings.retrieval_method
        d_k = int(dense_top_k or self.settings.dense_top_k)
        s_k = int(sparse_top_k or self.settings.sparse_top_k)
        h_k = int(hybrid_top_k or self.settings.hybrid_top_k)
        r_k = int(rerank_top_k or self.settings.rerank_top_k)
        k_rrf = int(rrf_k or self.settings.rrf_k)

        t0 = time.perf_counter()
        # Ensure FAISS matches SQLite if chunks exist and index wasn't built yet
        if (
            chosen != "BM25 (Sparse)"
            and not self.vector_store.store.is_ready
            and len(self.storage.list_chunks()) > 0
        ):
            self.vector_store.store.rebuild(self.storage.list_chunks())

        initial_results: List[Dict[str, Any]] = []
        final_results: List[Dict[str, Any]] = []
        debug: Dict[str, Any] = {"method": chosen}
        rerank_warning: Optional[str] = None

        if chosen == "Vector RAG (Dense)":
            final_results, lat = self.hybrid_retriever.retrieve_dense(
                query, top_k=r_k, doc_ids=doc_ids
            )
            initial_results = list(final_results)
            debug["dense_latency_ms"] = lat
        elif chosen == "BM25 (Sparse)":
            final_results, lat = self.hybrid_retriever.retrieve_bm25(
                query, top_k=r_k, doc_ids=doc_ids
            )
            initial_results = list(final_results)
            debug["bm25_latency_ms"] = lat
        elif chosen == "Hybrid RAG (RRF)":
            fused, h_debug = self.hybrid_retriever.retrieve_hybrid(
                query,
                dense_top_k=d_k,
                sparse_top_k=s_k,
                hybrid_top_k=h_k,
                rrf_k=k_rrf,
                doc_ids=doc_ids,
            )
            initial_results = list(fused)
            final_results = fused[:r_k]
            debug.update(h_debug)
        else:  # "Hybrid RAG + Reranker"
            fused, h_debug = self.hybrid_retriever.retrieve_hybrid(
                query,
                dense_top_k=d_k,
                sparse_top_k=s_k,
                hybrid_top_k=h_k,
                rrf_k=k_rrf,
                doc_ids=doc_ids,
            )
            initial_results = list(fused)
            debug.update(h_debug)
            try:
                reranked, rerank_ms = self.reranker.rerank(query, fused, top_k=r_k)
                final_results = reranked
                debug["rerank_latency_ms"] = rerank_ms
            except Exception as exc:
                logger.warning("Reranker unavailable, falling back to RRF order: %s", exc)
                rerank_warning = str(exc)
                final_results = fused[:r_k]
                debug["rerank_latency_ms"] = 0.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        debug["total_retrieval_ms"] = total_ms
        if rerank_warning:
            debug["rerank_warning"] = rerank_warning

        return {
            "method": chosen,
            "initial_results": initial_results,
            "results": final_results,
            "latency_ms": total_ms,
            "debug": debug,
        }

    def ask(
        self,
        question: str,
        method: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        rerank_top_k: Optional[int] = None,
        dense_top_k: Optional[int] = None,
        sparse_top_k: Optional[int] = None,
        hybrid_top_k: Optional[int] = None,
        log_to_db: bool = True,
    ) -> Dict[str, Any]:
        """Full end-to-end RAG query: retrieve -> rerank -> Gemini answer + citations."""
        retrieval = self.retrieve(
            query=question,
            method=method,
            doc_ids=doc_ids,
            dense_top_k=dense_top_k,
            sparse_top_k=sparse_top_k,
            hybrid_top_k=hybrid_top_k,
            rerank_top_k=rerank_top_k,
        )
        gen = self.llm.answer_with_context(
            question=question,
            retrieved_chunks=retrieval["results"],
        )
        total_latency_ms = retrieval["latency_ms"] + gen["latency_ms"]

        if log_to_db:
            self.storage.log_qa(
                question=question,
                answer=gen["answer"],
                retrieval_method=retrieval["method"],
                citations=gen["citations"],
                contexts=[
                    {
                        "chunk_id": c.get("chunk_id"),
                        "doc_title": c.get("doc_title"),
                        "page_number": c.get("page_number"),
                        "text": c.get("text", ""),
                        "score": c.get("score"),
                    }
                    for c in retrieval["results"]
                ],
                latency_ms=total_latency_ms,
                model_name=gen["model"],
            )

        return {
            **gen,
            "retrieval_method": retrieval["method"],
            "initial_results": retrieval["initial_results"],
            "retrieved_chunks": retrieval["results"],
            "retrieval_latency_ms": retrieval["latency_ms"],
            "total_latency_ms": total_latency_ms,
            "debug": retrieval["debug"],
        }

    def analyze_paper(
        self,
        doc_id: str,
        task_key: str,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """Retrieve the most pertinent chunks from one paper and run structured analysis."""
        doc = self.storage.get_document(doc_id)
        if not doc:
            raise ValueError(f"Document not found: {doc_id}")

        spec = ANALYSIS_TASKS[task_key]
        # For broad summaries, also include early pages (title/abstract/intro) + retrieved chunks
        doc_chunks = self.storage.list_chunks(doc_ids=[doc_id])
        selected_chunks: List[Dict[str, Any]] = []
        seen = set()

        if len(doc_chunks) <= top_k:
            selected_chunks = doc_chunks
        else:
            retrieval = self.retrieve(
                query=spec["query"],
                method=self.settings.retrieval_method,
                doc_ids=[doc_id],
                rerank_top_k=top_k,
                hybrid_top_k=max(top_k * 2, 12),
            )
            if task_key in {"summary", "objective"} and doc_chunks:
                for c in doc_chunks[:2]:
                    selected_chunks.append(c)
                    seen.add(c["chunk_id"])
            for c in retrieval["results"]:
                if c["chunk_id"] not in seen:
                    selected_chunks.append(c)
                    seen.add(c["chunk_id"])

        return self.analyzer.analyze_paper(
            task_key=task_key,
            paper_title=doc["title"],
            chunks=selected_chunks,
        )

    def compare_papers(
        self,
        doc_ids: List[str],
        focus_aspects: Optional[List[str]] = None,
        custom_question: Optional[str] = None,
        chunks_per_paper: int = 6,
    ) -> Dict[str, Any]:
        """Retrieve key chunks for each selected paper and generate comparative review."""
        query = (
            custom_question.strip()
            if custom_question and custom_question.strip()
            else "objective methodology architecture dataset benchmark results findings limitations future work"
        )
        papers_chunks: Dict[str, List[Dict[str, Any]]] = {}
        for did in doc_ids:
            doc = self.storage.get_document(did)
            if not doc:
                continue
            ret = self.retrieve(
                query=query,
                method=self.settings.retrieval_method,
                doc_ids=[did],
                rerank_top_k=chunks_per_paper,
                hybrid_top_k=max(chunks_per_paper * 2, 10),
            )
            papers_chunks[doc["title"]] = ret["results"]

        return self.analyzer.compare_papers(
            papers_chunks=papers_chunks,
            focus_aspects=focus_aspects,
            custom_question=custom_question,
        )


class FAISSVectorStoreWrapper:
    """Thin lazy wrapper keeping pipeline startup instantaneous before first vector call."""

    def __init__(self, embedding_manager: EmbeddingManager) -> None:
        from modules.vector_store import FAISSVectorStore

        self.store = FAISSVectorStore(embedding_manager=embedding_manager)
