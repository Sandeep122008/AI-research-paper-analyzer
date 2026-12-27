"""Compare Research Papers page for side-by-side multi-paper synthesis."""

from __future__ import annotations

import streamlit as st

from modules.citation_manager import CitationManager
from modules.llm_generator import GeminiLLMError
from modules.pipeline import RAGPipeline
from ui.theme import render_hero

DEFAULT_ASPECTS = [
    "Research Objective",
    "Methodology & Architecture",
    "Datasets & Benchmarks",
    "Algorithms & Models",
    "Quantitative Results",
    "Strengths",
    "Limitations",
    "Future Directions",
]


def render(pipeline: RAGPipeline) -> None:
    render_hero(
        "Compare Research Papers",
        "Select two or more papers to synthesize objectives, architectures, datasets, metrics, strengths, and limitations side by side.",
    )

    docs = pipeline.storage.list_documents()
    if len(docs) < 2:
        st.info(
            f"Upload at least **2** research papers to compare (currently {len(docs)} in library)."
        )
        return

    if not pipeline.llm.is_configured:
        st.warning("GEMINI_API_KEY is required for AI paper comparison. Configure it in **Settings**.")

    doc_map = {f"{d['title']} ({d['page_count']}p)": d["doc_id"] for d in docs}
    selected_labels = st.multiselect(
        "Select 2 or more papers to compare",
        options=list(doc_map.keys()),
        default=list(doc_map.keys())[:2],
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        aspects = st.multiselect(
            "Comparison Dimensions",
            options=DEFAULT_ASPECTS,
            default=DEFAULT_ASPECTS[:6],
        )
    with col2:
        chunks_per_paper = st.slider("Chunks per Paper", min_value=3, max_value=12, value=6)

    custom_q = st.text_input(
        "Optional custom comparison focus",
        placeholder="e.g., Compare inference latency, training cost, and scalability across papers...",
    )

    if st.button(
        "Compare Selected Papers",
        type="primary",
        disabled=len(selected_labels) < 2 or not pipeline.llm.is_configured,
    ):
        selected_ids = [doc_map[lbl] for lbl in selected_labels]
        with st.spinner("Retrieving relevant excerpts and synthesizing comparative review..."):
            try:
                res = pipeline.compare_papers(
                    doc_ids=selected_ids,
                    focus_aspects=aspects or DEFAULT_ASPECTS,
                    custom_question=custom_q,
                    chunks_per_paper=int(chunks_per_paper),
                )
                st.session_state["last_comparison_output"] = {
                    "papers": selected_labels,
                    **res,
                }
            except GeminiLLMError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Comparison error: {exc}")

    output = st.session_state.get("last_comparison_output")
    if output:
        st.markdown("### Comparative Analysis")
        st.markdown(output["content"])
        st.caption(
            f"Model: `{output.get('model', '—')}` | Latency: `{output.get('latency_ms', 0):.0f} ms`"
        )
        if output.get("citations"):
            with st.expander(f"Inspect Source Citations ({len(output['citations'])})"):
                st.markdown(CitationManager.format_citations_markdown(output["citations"]))
        st.download_button(
            "Download Comparison (Markdown)",
            data=output["content"],
            file_name="paper_comparison.md",
            mime="text/markdown",
        )
