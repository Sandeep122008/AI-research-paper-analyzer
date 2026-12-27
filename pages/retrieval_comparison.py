"""Experimental Retrieval Comparison page comparing Dense, BM25, Hybrid RRF, and Hybrid + Reranker."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import RETRIEVAL_METHODS
from evaluation.comparison import run_retrieval_comparison
from evaluation.dataset import list_saved_datasets, load_dataset_bytes, load_dataset_file
from modules.pipeline import RAGPipeline
from ui.theme import METHOD_COLORS, render_hero, style_plotly_fig


def render(pipeline: RAGPipeline) -> None:
    render_hero(
        "Retrieval Method Comparison",
        "Run real side-by-side experiments across Basic Vector RAG, BM25 Search, Hybrid RAG (RRF), and Hybrid RAG + Cross-Encoder Reranking.",
    )

    if not pipeline.storage.list_chunks():
        st.warning("Upload and process at least one PDF research paper before running retrieval comparisons.")
        return

    c1, c2, c3 = st.columns([1.4, 1.4, 0.8])
    saved_files = list_saved_datasets()
    samples = []
    dataset_name = "sample_eval_dataset"

    with c1:
        source_mode = st.radio(
            "Dataset Source", ["Saved Dataset", "Upload JSON/CSV"], horizontal=True
        )
        if source_mode == "Saved Dataset" and saved_files:
            chosen = st.selectbox("Select Dataset", saved_files, format_func=lambda p: p.name)
            dataset_name = chosen.stem
            samples = load_dataset_file(chosen)
        elif source_mode == "Upload JSON/CSV":
            up = st.file_uploader("Upload Dataset", type=["json", "csv"])
            if up:
                dataset_name = up.name.rsplit(".", 1)[0]
                try:
                    samples = load_dataset_bytes(up.name, up.getvalue())
                except Exception as exc:
                    st.error(str(exc))

    with c2:
        selected_methods = st.multiselect(
            "Methods to Benchmark",
            options=RETRIEVAL_METHODS,
            default=list(RETRIEVAL_METHODS),
        )
        gen_answers = st.checkbox(
            "Also generate Gemini answers (scores Faithfulness & Answer Relevancy)",
            value=False,
            disabled=not pipeline.llm.is_configured,
        )

    with c3:
        top_k = st.number_input("Final Top-K", min_value=1, max_value=12, value=5)
        st.markdown("<div style='height: 1.3rem;'></div>", unsafe_allow_html=True)
        run_btn = st.button(
            "Run Benchmark",
            type="primary",
            width='stretch',
            disabled=not samples or not selected_methods,
        )

    if run_btn:
        progress = st.progress(0.0, text="Running retrieval experiment...")
        try:
            outcome = run_retrieval_comparison(
                pipeline=pipeline,
                samples=samples,
                methods=selected_methods,
                top_k=int(top_k),
                generate_answers=gen_answers,
                progress_callback=lambda f, t: progress.progress(min(1.0, f), text=t),
            )
            pipeline.storage.save_comparison(
                comparison_id=outcome["comparison_id"],
                dataset_name=dataset_name,
                results=outcome["results"],
            )
            st.session_state["last_benchmark"] = outcome
            st.success("Benchmark completed using real retrieval runs!")
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")

    # Show current session run or latest saved run
    bench = st.session_state.get("last_benchmark")
    if not bench:
        saved_cmps = pipeline.storage.list_comparisons(limit=1)
        if saved_cmps:
            bench = {
                "comparison_id": saved_cmps[0]["comparison_id"],
                "results": saved_cmps[0]["results"],
                "details_by_method": {},
                "used_llm": any(r.get("used_llm") for r in saved_cmps[0]["results"]),
            }

    if not bench:
        st.info(
            "Click **Run Benchmark** above to execute all 4 retrieval pipelines on your uploaded "
            "research papers. All metrics are computed live from real runs."
        )
        return

    df = pd.DataFrame(bench["results"])
    st.markdown(f"#### Benchmark Summary (`{bench['comparison_id']}`)")

    display_cols = [
        "method",
        "retrieval_relevance",
        "context_precision",
        "context_recall",
        "mrr",
        "hit_rate",
        "faithfulness",
        "answer_relevancy",
        "avg_latency_ms",
    ]
    present_cols = [c for c in display_cols if c in df.columns and df[c].notna().any()]
    st.dataframe(df[present_cols], width='stretch', hide_index=True)

    # Interactive Plotly charts
    quality_metrics = [
        c
        for c in [
            "retrieval_relevance",
            "context_precision",
            "context_recall",
            "mrr",
            "faithfulness",
            "answer_relevancy",
        ]
        if c in df.columns and df[c].notna().any()
    ]

    ch1, ch2 = st.columns([1.25, 1.0])
    with ch1:
        long_df = df.melt(
            id_vars=["method"],
            value_vars=quality_metrics,
            var_name="Metric",
            value_name="Score",
        )
        long_df["Metric"] = long_df["Metric"].str.replace("_", " ").str.title()
        fig_bar = px.bar(
            long_df,
            x="Metric",
            y="Score",
            color="method",
            barmode="group",
            color_discrete_map=METHOD_COLORS,
            range_y=[0, 1.05],
            title="Quality Metrics by Retrieval Strategy",
        )
        st.plotly_chart(style_plotly_fig(fig_bar, height=370), width='stretch')

    with ch2:
        fig_scatter = px.scatter(
            df,
            x="avg_latency_ms",
            y="retrieval_relevance",
            color="method",
            size=[18] * len(df),
            text="method",
            color_discrete_map=METHOD_COLORS,
            title="Latency vs Retrieval Relevance Trade-off",
            labels={
                "avg_latency_ms": "Average Latency (ms)",
                "retrieval_relevance": "Retrieval Relevance",
            },
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_yaxes(range=[-0.05, 1.08])
        st.plotly_chart(style_plotly_fig(fig_scatter, height=370), width='stretch')

    # Radar comparison
    if len(quality_metrics) >= 3:
        fig_radar = go.Figure()
        pretty = [m.replace("_", " ").title() for m in quality_metrics]
        for _, row in df.iterrows():
            vals = [float(row[m]) if pd.notna(row[m]) else 0.0 for m in quality_metrics]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=pretty + [pretty[0]],
                    fill="toself",
                    name=row["method"],
                    line=dict(color=METHOD_COLORS.get(row["method"])),
                    opacity=0.65,
                )
            )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Multi-Metric Radar Profile",
        )
        st.plotly_chart(style_plotly_fig(fig_radar, height=380), width='stretch')

    details_by_method = bench.get("details_by_method") or {}
    if details_by_method:
        st.markdown("##### Per-Query Drill-Down")
        chosen_m = st.selectbox("Inspect Method", list(details_by_method.keys()))
        st.dataframe(pd.DataFrame(details_by_method[chosen_m]), width='stretch', hide_index=True)
