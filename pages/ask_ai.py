"""Ask AI chat page with Hybrid RAG, Cross-Encoder reranking inspector, and citations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import RETRIEVAL_METHODS
from modules.citation_manager import CitationManager
from modules.llm_generator import GeminiLLMError
from modules.pipeline import RAGPipeline
from ui.theme import render_hero


def _render_retrieval_inspector(msg: dict) -> None:
    """Display citations, retrieved context previews, and initial vs reranked rankings."""
    citations = msg.get("citations") or []
    cited = msg.get("cited_sources") or []
    initial = msg.get("initial_results") or []
    final = msg.get("retrieved_chunks") or []
    debug = msg.get("debug") or {}

    if cited:
        pills = " ".join(
            f'<span class="citation-pill">[Source {c["source_num"]}] {c["doc_title"][:35]} · p.{c["page_number"]}</span>'
            for c in cited
        )
        st.markdown(f"**Cited Sources:** {pills}", unsafe_allow_html=True)

    meta_parts = [
        f"Method: `{msg.get('retrieval_method', '')}`",
        f"Retrieval: `{msg.get('retrieval_latency_ms', 0):.1f} ms`",
        f"Total: `{msg.get('total_latency_ms', 0):.1f} ms`",
        f"Chunks: `{len(final)}`",
    ]
    if debug.get("overlap_count") is not None:
        meta_parts.append(f"Dense∩BM25: `{debug['overlap_count']}`")
    st.caption("  |  ".join(meta_parts))

    if debug.get("rerank_warning"):
        st.warning(f"Cross-Encoder fallback triggered: {debug['rerank_warning']}")

    if final:
        with st.expander("Inspect Retrieved Context & Reranking Comparison"):
            tab_ctx, tab_rank, tab_cit = st.tabs(
                ["Retrieved Chunks", "Initial vs Reranked Ranking", "All Available Citations"]
            )
            with tab_ctx:
                for idx, chunk in enumerate(final, start=1):
                    src_tag = chunk.get("retrieval_source", "retrieved")
                    badge_cls = (
                        "badge-rerank"
                        if "rerank_score" in chunk
                        else "badge-hybrid"
                        if "+" in src_tag
                        else "badge-dense"
                        if src_tag == "dense"
                        else "badge-bm25"
                    )
                    score_val = chunk.get("rerank_score", chunk.get("rrf_score", chunk.get("score")))
                    score_txt = f"{score_val:.4f}" if isinstance(score_val, (int, float)) else "—"
                    delta = chunk.get("rank_delta")
                    delta_txt = (
                        f" | Δ Rank: {delta:+d}" if isinstance(delta, int) else ""
                    )
                    st.markdown(
                        f"**[Source {idx}] {chunk.get('doc_title')} — Page {chunk.get('page_number')}** "
                        f'<span class="badge {badge_cls}">{src_tag}</span> '
                        f"`score={score_txt}{delta_txt}`",
                        unsafe_allow_html=True,
                    )
                    st.text(chunk.get("text", "")[:900])
                    st.divider()

            with tab_rank:
                rank_rows = []
                for idx, c in enumerate(final, start=1):
                    rank_rows.append(
                        {
                            "Final Rank": c.get("reranked_rank", idx),
                            "Initial Rank": c.get("initial_rank", "—"),
                            "Δ Rank": c.get("rank_delta", 0)
                            if c.get("rank_delta") is not None
                            else "—",
                            "Paper": str(c.get("doc_title", ""))[:36],
                            "Page": c.get("page_number"),
                            "Matched By": c.get("retrieval_source", ""),
                            "RRF Score": round(c["rrf_score"], 4)
                            if isinstance(c.get("rrf_score"), (int, float))
                            else None,
                            "Rerank Score": round(c["rerank_score"], 4)
                            if isinstance(c.get("rerank_score"), (int, float))
                            else None,
                        }
                    )
                st.dataframe(pd.DataFrame(rank_rows), width='stretch', hide_index=True)

                if initial and len(initial) > len(final):
                    st.caption(
                        f"Showing top {len(final)} final chunks reranked from {len(initial)} initial candidate chunks."
                    )

            with tab_cit:
                st.markdown(CitationManager.format_citations_markdown(citations))


def render(pipeline: RAGPipeline) -> None:
    render_hero(
        "Ask AI — Technical Q&A with Citations",
        "Ask grounded questions across your uploaded papers. Every answer cites exact papers & page numbers.",
    )

    docs = pipeline.storage.list_documents()
    if not docs:
        st.warning("Upload at least one PDF research paper before asking questions.")
        return

    if not pipeline.llm.is_configured:
        st.warning(
            "GEMINI_API_KEY is not configured. Retrieval works immediately, and you can add your "
            "API key in `.env` or temporarily in **Settings** to enable Gemini answer generation."
        )

    # Controls bar
    c1, c2, c3, c4 = st.columns([1.4, 1.4, 0.7, 0.7])
    with c1:
        default_idx = (
            RETRIEVAL_METHODS.index(pipeline.settings.retrieval_method)
            if pipeline.settings.retrieval_method in RETRIEVAL_METHODS
            else 3
        )
        method = st.selectbox("Retrieval Strategy", RETRIEVAL_METHODS, index=default_idx)
    with c2:
        doc_map = {f"{d['title'][:45]} ({d['page_count']}p)": d["doc_id"] for d in docs}
        selected_labels = st.multiselect(
            "Scope to Papers (optional)",
            options=list(doc_map.keys()),
            placeholder="All uploaded papers",
        )
        doc_ids = [doc_map[lbl] for lbl in selected_labels] if selected_labels else None
    with c3:
        hybrid_top_k = st.number_input(
            "Candidates (K)",
            min_value=3,
            max_value=30,
            value=int(pipeline.settings.hybrid_top_k),
            step=1,
        )
    with c4:
        rerank_top_k = st.number_input(
            "Final Top-K",
            min_value=1,
            max_value=15,
            value=int(pipeline.settings.rerank_top_k),
            step=1,
        )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    btn_col1, btn_col2 = st.columns([6, 1])
    with btn_col2:
        if st.session_state.chat_messages and st.button("Clear Chat", width='stretch'):
            st.session_state.chat_messages = []
            st.rerun()

    # Render conversation history
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("retrieved_chunks") is not None:
                _render_retrieval_inspector(msg)

    question = st.chat_input("Ask a technical question about your uploaded research papers...")
    if question:
        st.session_state.chat_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if pipeline.llm.is_configured:
                with st.spinner(f"Running {method} and generating cited answer via {pipeline.settings.gemini_model}..."):
                    try:
                        res = pipeline.ask(
                            question=question,
                            method=method,
                            doc_ids=doc_ids,
                            hybrid_top_k=int(hybrid_top_k),
                            rerank_top_k=int(rerank_top_k),
                        )
                        st.markdown(res["answer"])
                        msg_payload = {
                            "role": "assistant",
                            "content": res["answer"],
                            **res,
                        }
                        _render_retrieval_inspector(msg_payload)
                        st.session_state.chat_messages.append(msg_payload)
                    except GeminiLLMError as exc:
                        st.error(str(exc))
                    except Exception as exc:
                        st.error(f"Pipeline error: {exc}")
            else:
                with st.spinner(f"Running retrieval preview ({method}) without Gemini key..."):
                    try:
                        ret = pipeline.retrieve(
                            query=question,
                            method=method,
                            doc_ids=doc_ids,
                            hybrid_top_k=int(hybrid_top_k),
                            rerank_top_k=int(rerank_top_k),
                        )
                        preview_msg = (
                            "Gemini API key is not configured yet, so I performed **retrieval only** "
                            f"using **{method}** and retrieved **{len(ret['results'])}** relevant chunk(s). "
                            "Inspect them below, or configure `GEMINI_API_KEY` in **Settings** to generate full cited answers."
                        )
                        st.markdown(preview_msg)
                        msg_payload = {
                            "role": "assistant",
                            "content": preview_msg,
                            "retrieval_method": ret["method"],
                            "retrieval_latency_ms": ret["latency_ms"],
                            "total_latency_ms": ret["latency_ms"],
                            "retrieved_chunks": ret["results"],
                            "initial_results": ret["initial_results"],
                            "debug": ret["debug"],
                            "citations": [],
                            "cited_sources": [],
                        }
                        _render_retrieval_inspector(msg_payload)
                        st.session_state.chat_messages.append(msg_payload)
                    except Exception as exc:
                        st.error(f"Retrieval error: {exc}")
