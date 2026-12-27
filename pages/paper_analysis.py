"""Research Paper Analysis page covering summarization, objectives, methodology, datasets, algorithms, results, limitations, and future work."""

from __future__ import annotations

import streamlit as st

from modules.citation_manager import CitationManager
from modules.llm_generator import GeminiLLMError
from modules.paper_analyzer import ANALYSIS_TASKS
from modules.pipeline import RAGPipeline
from ui.theme import render_hero


def render(pipeline: RAGPipeline) -> None:
    render_hero(
        "Research Paper Analysis",
        "Generate structured, citation-grounded analyses: summary, objectives, methodology, datasets, algorithms, results, limitations, and future directions.",
    )

    docs = pipeline.storage.list_documents()
    if not docs:
        st.warning("Upload at least one PDF research paper to analyze.")
        return

    if not pipeline.llm.is_configured:
        st.warning(
            "GEMINI_API_KEY is required for structured paper analysis. Configure it in `.env` "
            "or temporarily in **Settings**."
        )

    doc_map = {f"{d['title']} ({d['page_count']} pages)": d for d in docs}
    selected_label = st.selectbox("Select Research Paper", list(doc_map.keys()))
    selected_doc = doc_map[selected_label]

    col1, col2 = st.columns([2, 1])
    with col1:
        task_options = {spec["label"]: key for key, spec in ANALYSIS_TASKS.items()}
        chosen_labels = st.multiselect(
            "Select Analysis Modules",
            options=list(task_options.keys()),
            default=[
                ANALYSIS_TASKS["summary"]["label"],
                ANALYSIS_TASKS["objective"]["label"],
                ANALYSIS_TASKS["methodology"]["label"],
            ],
        )
    with col2:
        top_k = st.slider("Context Chunks per Task", min_value=4, max_value=14, value=8)

    btn_l, btn_r = st.columns([1, 1])
    with btn_l:
        run_selected = st.button(
            "Run Selected Analyses",
            type="primary",
            width='stretch',
            disabled=not chosen_labels or not pipeline.llm.is_configured,
        )
    with btn_r:
        run_all = st.button(
            "Generate Full 8-Section Report",
            width='stretch',
            disabled=not pipeline.llm.is_configured,
        )

    tasks_to_run = (
        list(ANALYSIS_TASKS.keys())
        if run_all
        else [task_options[lbl] for lbl in chosen_labels]
        if run_selected
        else []
    )

    state_key = f"analysis_results_{selected_doc['doc_id']}"
    if tasks_to_run:
        results = st.session_state.get(state_key, {})
        progress = st.progress(0.0, text="Starting structured analysis...")
        for idx, t_key in enumerate(tasks_to_run):
            label = ANALYSIS_TASKS[t_key]["label"]
            progress.progress(idx / len(tasks_to_run), text=f"Analyzing: {label}...")
            try:
                results[t_key] = pipeline.analyze_paper(
                    doc_id=selected_doc["doc_id"],
                    task_key=t_key,
                    top_k=int(top_k),
                )
            except GeminiLLMError as exc:
                st.error(f"Gemini error during {label}: {exc}")
                break
            except Exception as exc:
                st.error(f"Failed during {label}: {exc}")
        progress.progress(1.0, text="Analysis complete.")
        st.session_state[state_key] = results

    stored_results = st.session_state.get(state_key, {})
    if stored_results:
        markdown_export = [f"# Research Paper Analysis: {selected_doc['title']}\n"]
        markdown_export.append(f"**Authors:** {selected_doc.get('authors') or 'Unknown'}\n")
        for t_key in ANALYSIS_TASKS:
            if t_key not in stored_results:
                continue
            item = stored_results[t_key]
            st.markdown(f"### {item['label']}")
            st.markdown(item["content"])
            if item.get("citations"):
                with st.expander(f"View Sources for {item['label']} ({len(item['citations'])})"):
                    st.markdown(CitationManager.format_citations_markdown(item["citations"]))
            st.caption(f"Latency: {item.get('latency_ms', 0):.0f} ms | Model: {item.get('model', '—')}")
            st.divider()

            markdown_export.append(f"## {item['label']}\n\n{item['content']}\n")

        st.download_button(
            "Download Analysis Report (Markdown)",
            data="\n".join(markdown_export),
            file_name=f"{selected_doc['doc_id']}_analysis.md",
            mime="text/markdown",
        )
