"""Settings page for Gemini API configuration, models, chunking, retrieval params, and maintenance."""

from __future__ import annotations

import streamlit as st

from config import AVAILABLE_GEMINI_MODELS, RETRIEVAL_METHODS
from modules.pipeline import RAGPipeline
from ui.theme import render_hero


def render(pipeline: RAGPipeline) -> None:
    render_hero(
        "Settings & Configuration",
        "Configure Google Gemini models, embeddings, reranker, chunking defaults, and Hybrid RAG parameters.",
    )

    s = pipeline.settings

    with st.form("settings_form"):
        st.markdown("##### Google Gemini API")
        key_status = (
            "Configured (via environment or active session)"
            if pipeline.llm.is_configured
            else "Not configured — set GEMINI_API_KEY in `.env` or enter below for this session"
        )
        st.caption(f"API Key Status: **{key_status}**")

        session_api_key = st.text_input(
            "Session Gemini API Key (optional override — never saved to disk)",
            type="password",
            placeholder="Paste key for this session only...",
        )

        gc1, gc2 = st.columns(2)
        with gc1:
            gemini_model = st.selectbox(
                "Gemini Model",
                options=AVAILABLE_GEMINI_MODELS,
                index=(
                    AVAILABLE_GEMINI_MODELS.index(s.gemini_model)
                    if s.gemini_model in AVAILABLE_GEMINI_MODELS
                    else 0
                ),
            )
        with gc2:
            max_output_tokens = st.number_input(
                "Max Output Tokens",
                min_value=256,
                max_value=8192,
                value=int(s.max_output_tokens),
                step=128,
            )

        st.divider()
        st.markdown("##### Embedding & Reranking Models")
        mc1, mc2 = st.columns(2)
        with mc1:
            embedding_model = st.text_input(
                "Sentence Transformer Embedding Model",
                value=s.embedding_model,
            )
        with mc2:
            reranker_model = st.text_input(
                "Cross-Encoder Reranker Model",
                value=s.reranker_model,
            )

        st.divider()
        st.markdown("##### Chunking & Hybrid Retrieval Defaults")
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            chunk_size = st.number_input("Default Chunk Size", 200, 4000, int(s.chunk_size), 50)
            dense_top_k = st.number_input("Dense Top-K", 1, 50, int(s.dense_top_k), 1)
        with rc2:
            chunk_overlap = st.number_input(
                "Default Chunk Overlap", 0, int(chunk_size) - 50, min(int(s.chunk_overlap), int(chunk_size) - 50), 25
            )
            sparse_top_k = st.number_input("BM25 Top-K", 1, 50, int(s.sparse_top_k), 1)
        with rc3:
            rrf_k = st.number_input("RRF Smoothing Constant (k)", 1, 200, int(s.rrf_k), 5)
            hybrid_top_k = st.number_input("Hybrid Candidate Top-K", 1, 50, int(s.hybrid_top_k), 1)

        rc4, rc5 = st.columns(2)
        with rc4:
            rerank_top_k = st.number_input("Reranked Final Top-K", 1, 20, int(s.rerank_top_k), 1)
        with rc5:
            retrieval_method = st.selectbox(
                "Default Retrieval Method",
                options=RETRIEVAL_METHODS,
                index=(
                    RETRIEVAL_METHODS.index(s.retrieval_method)
                    if s.retrieval_method in RETRIEVAL_METHODS
                    else 3
                ),
            )

        submitted = st.form_submit_button("Save Settings", type="primary")
        if submitted:
            updates = {
                "gemini_model": gemini_model,
                "max_output_tokens": int(max_output_tokens),
                "embedding_model": embedding_model.strip(),
                "reranker_model": reranker_model.strip(),
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
                "dense_top_k": int(dense_top_k),
                "sparse_top_k": int(sparse_top_k),
                "hybrid_top_k": int(hybrid_top_k),
                "rerank_top_k": int(rerank_top_k),
                "rrf_k": int(rrf_k),
                "retrieval_method": retrieval_method,
            }
            pipeline.update_settings(
                updates,
                api_key=session_api_key.strip() if session_api_key.strip() else None,
            )
            st.success("Settings saved and applied.")

    st.divider()
    st.markdown("##### Diagnostics & Maintenance")
    d1, d2, d3 = st.columns(3)
    with d1:
        if st.button("Test Gemini API Connection", width='stretch'):
            with st.spinner("Testing Gemini connectivity..."):
                res = pipeline.llm.test_connection()
                if res["ok"]:
                    st.success(f"Connected to `{res['model']}` in {res['latency_ms']:.0f} ms.")
                else:
                    st.error(f"Connection failed: {res['error']}")
    with d2:
        if st.button("Rebuild Vector & BM25 Indexes", width='stretch'):
            with st.spinner("Rebuilding indexes..."):
                try:
                    stats = pipeline.rebuild_indexes()
                    st.success(f"FAISS: {stats['faiss_count']} | BM25: {stats['bm25_count']}")
                except Exception as exc:
                    st.error(f"Rebuild failed: {exc}")
    with d3:
        if st.button("Clear Q&A History", width='stretch'):
            pipeline.storage.clear_qa_history()
            st.session_state["chat_messages"] = []
            st.success("Q&A history cleared.")
