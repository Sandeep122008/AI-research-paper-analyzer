"""Main Streamlit entry point for AI Research Paper Analyzer."""

from __future__ import annotations

import streamlit as st

from modules.pipeline import RAGPipeline
from pages import (
    ask_ai,
    compare_papers,
    dashboard,
    document_library,
    evaluation_dashboard,
    paper_analysis,
    retrieval_comparison,
    settings,
    upload,
)
from ui.theme import inject_theme

st.set_page_config(
    page_title="AI Research Paper Analyzer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing RAG pipeline...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


NAV_ITEMS = {
    "Dashboard": dashboard.render,
    "Upload Research Papers": upload.render,
    "Document Library": document_library.render,
    "Ask AI": ask_ai.render,
    "Research Paper Analysis": paper_analysis.render,
    "Compare Research Papers": compare_papers.render,
    "RAG Evaluation": evaluation_dashboard.render,
    "Retrieval Comparison": retrieval_comparison.render,
    "Settings": settings.render,
}


def main() -> None:
    inject_theme()
    pipeline = get_pipeline()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <div class="brand-title">🔬 AI Research Paper Analyzer</div>
                <div class="brand-sub">Hybrid RAG · Reranker · Evaluation</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=list(NAV_ITEMS.keys()),
            label_visibility="collapsed",
        )

        st.divider()
        metrics = pipeline.storage.get_dashboard_metrics()
        gemini_ok = pipeline.llm.is_configured
        dot_cls = "status-ok" if gemini_ok else "status-warn"
        gem_label = "Gemini Ready" if gemini_ok else "API Key Missing"

        st.markdown(
            f"""
            <div style="font-size: 0.78rem; color: #334155; line-height: 1.8;">
                <div><span class="status-dot {dot_cls}"></span><strong>{gem_label}</strong></div>
                <div>Model: <code>{pipeline.settings.gemini_model}</code></div>
                <div>Papers: <strong>{metrics['total_papers']}</strong> · Chunks: <strong>{metrics['total_chunks']}</strong></div>
                <div>RRF k: <code>{pipeline.settings.rrf_k}</code> · Top-K: <code>{pipeline.settings.rerank_top_k}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    NAV_ITEMS[selected_page](pipeline)


if __name__ == "__main__":
    main()
