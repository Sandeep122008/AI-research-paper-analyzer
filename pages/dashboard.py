"""Executive Dashboard page displaying live metrics, comparisons, and activity feed."""

from __future__ import annotations

import html

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.pipeline import RAGPipeline
from ui.theme import METHOD_COLORS, PALETTE, render_hero, render_kpi_card, style_plotly_fig


def render(pipeline: RAGPipeline) -> None:
    render_hero(
        "AI Research Paper Analyzer",
        "Hybrid RAG (FAISS Dense + BM25 + RRF + Cross-Encoder Reranking) powered by Google Gemini & automated RAG evaluation.",
    )

    metrics = pipeline.storage.get_dashboard_metrics()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Uploaded Papers",
            str(metrics["total_papers"]),
            f"{metrics['total_pages']} total pages",
            accent=PALETTE["primary"],
        )
    with c2:
        render_kpi_card(
            "Processed Chunks",
            str(metrics["total_chunks"]),
            f"Size {pipeline.settings.chunk_size} / Overlap {pipeline.settings.chunk_overlap}",
            accent=PALETTE["accent"],
        )
    with c3:
        render_kpi_card(
            "Questions Asked",
            str(metrics["total_questions"]),
            "Logged in Q&A history",
            accent=PALETTE["purple"],
        )
    with c4:
        faith_str = (
            f"{metrics['avg_faithfulness']:.2f}"
            if metrics["avg_faithfulness"] is not None
            else "—"
        )
        render_kpi_card(
            "Avg Faithfulness",
            faith_str,
            f"Across {metrics['total_evaluations']} eval runs"
            if metrics["total_evaluations"]
            else "Run evaluation to measure",
            accent=PALETTE["success"],
        )
    with c5:
        rel_str = (
            f"{metrics['avg_relevancy']:.2f}"
            if metrics["avg_relevancy"] is not None
            else "—"
        )
        render_kpi_card(
            "Avg Relevancy",
            rel_str,
            f"Across {metrics['total_evaluations']} eval runs"
            if metrics["total_evaluations"]
            else "Run evaluation to measure",
            accent=PALETTE["warning"],
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Architecture strip
    st.markdown("##### Hybrid RAG Architecture Pipeline")
    stages = [
        ("1. PDF Ingest", "PyMuPDF + Validation"),
        ("2. Chunk & Embed", "LangChain + MiniLM"),
        ("3. Dual Retrieval", "FAISS Dense + BM25"),
        ("4. Rank Fusion", f"RRF (k={pipeline.settings.rrf_k})"),
        ("5. Rerank", "Cross-Encoder"),
        ("6. Generate & Cite", f"{pipeline.settings.gemini_model}"),
        ("7. Evaluate", "RAGAS / DeepEval"),
    ]
    cols = st.columns(len(stages))
    for col, (title, sub) in zip(cols, stages):
        with col:
            st.markdown(
                f"""
                <div class="pipeline-step">
                    <div class="step-title">{title}</div>
                    <div class="step-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    left, right = st.columns([1.35, 1.0])

    with left:
        st.markdown("##### Retrieval Method Comparison")
        comparisons = pipeline.storage.list_comparisons(limit=1)
        if comparisons:
            latest = comparisons[0]
            df = pd.DataFrame(latest["results"])
            metric_cols = [
                c
                for c in ["context_precision", "context_recall", "retrieval_relevance", "mrr"]
                if c in df.columns
            ]
            long_df = df.melt(
                id_vars=["method"],
                value_vars=metric_cols,
                var_name="Metric",
                value_name="Score",
            )
            long_df["Metric"] = long_df["Metric"].str.replace("_", " ").str.title()
            fig = px.bar(
                long_df,
                x="Metric",
                y="Score",
                color="method",
                barmode="group",
                color_discrete_map=METHOD_COLORS,
                range_y=[0, 1.05],
                title=f"Latest Benchmark — {latest['dataset_name']} ({latest['created_at']})",
            )
            st.plotly_chart(style_plotly_fig(fig, height=340), width='stretch')
        else:
            st.info(
                "No retrieval benchmark runs recorded yet. Upload research papers and run "
                "**Retrieval Comparison** to see real measured scores here (no simulated data)."
            )

    with right:
        st.markdown("##### Recent Activity")
        activities = pipeline.storage.list_activities(limit=10)
        if activities:
            for act in activities:
                st.markdown(
                    f"""
                    <div class="surface-card" style="padding: 0.65rem 0.9rem; margin-bottom: 0.5rem;">
                        <div style="font-size: 0.83rem; font-weight: 600; color: #0F172A;">
                            {html.escape(str(act['description']))}
                        </div>
                        <div style="font-size: 0.72rem; color: #64748B; margin-top: 0.15rem;">
                            <span class="badge badge-neutral">{html.escape(str(act['event_type']))}</span>
                            {html.escape(str(act['created_at']))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info(
                "Your workspace is clean and ready. Start by uploading one or more PDF "
                "research papers from **Upload Research Papers**."
            )

    # Latest Evaluation Trend
    evals = pipeline.storage.list_evaluations(limit=10)
    if evals:
        st.markdown("##### Recent Evaluation History")
        rows = []
        for e in reversed(evals):
            s = e["summary"]
            rows.append(
                {
                    "Run": f"{e['created_at'][:16]} ({e['framework'][:12]})",
                    "Method": e["retrieval_method"],
                    "Faithfulness": s.get("faithfulness"),
                    "Answer Relevancy": s.get("answer_relevancy"),
                    "Context Precision": s.get("context_precision"),
                    "Context Recall": s.get("context_recall"),
                    "Answer Correctness": s.get("answer_correctness"),
                }
            )
        eval_df = pd.DataFrame(rows)
        val_cols = [
            c
            for c in [
                "Faithfulness",
                "Answer Relevancy",
                "Context Precision",
                "Context Recall",
                "Answer Correctness",
            ]
            if eval_df[c].notna().any()
        ]
        if val_cols:
            fig_eval = px.line(
                eval_df,
                x="Run",
                y=val_cols,
                markers=True,
                range_y=[0, 1.05],
                title="Evaluation Metric Trend Across Runs",
            )
            st.plotly_chart(style_plotly_fig(fig_eval, height=300), width='stretch')
