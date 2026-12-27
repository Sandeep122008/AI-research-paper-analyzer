"""Automated RAG Evaluation Dashboard supporting RAGAS, Gemini Judge, Deterministic IR, and DeepEval."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import RETRIEVAL_METHODS
from evaluation.dataset import (
    EvaluationSample,
    SAMPLE_DATASET_PATH,
    list_saved_datasets,
    load_dataset_bytes,
    load_dataset_file,
    samples_to_dataframe,
)
from evaluation.deepeval_evaluator import DeepEvalEvaluator, is_deepeval_installed
from evaluation.ragas_evaluator import CORE_METRIC_KEYS, RAGASEvaluator
from modules.pipeline import RAGPipeline
from ui.theme import PALETTE, render_hero, render_kpi_card, style_plotly_fig


def _score_fmt(val) -> str:
    return f"{val:.3f}" if isinstance(val, (int, float)) else "—"


def _prepare_samples_with_pipeline(
    pipeline: RAGPipeline,
    samples: list[EvaluationSample],
    method: str,
    top_k: int,
    generate_answers: bool,
    progress,
) -> list[EvaluationSample]:
    """Run live retrieval (and optionally Gemini generation) on each eval sample."""
    prepared: list[EvaluationSample] = []
    for idx, s in enumerate(samples):
        progress.progress(
            idx / max(len(samples), 1) * 0.5,
            text=f"Retrieving context for {s.sample_id} ({idx + 1}/{len(samples)})...",
        )
        ret = pipeline.retrieve(query=s.question, method=method, rerank_top_k=top_k)
        contexts = [c.get("text", "") for c in ret["results"]]
        answer = s.answer
        if generate_answers and pipeline.llm.is_configured:
            gen = pipeline.llm.answer_with_context(s.question, ret["results"])
            answer = gen["answer"]
        prepared.append(
            EvaluationSample(
                sample_id=s.sample_id,
                question=s.question,
                ground_truth=s.ground_truth,
                answer=answer,
                contexts=contexts if contexts else s.contexts,
                relevant_keywords=s.relevant_keywords,
                source_paper=s.source_paper,
            )
        )
    return prepared


def render(pipeline: RAGPipeline) -> None:
    render_hero(
        "Automated RAG Evaluation",
        "Measure Faithfulness, Answer Relevancy, Context Precision, Context Recall, and Answer Correctness using RAGAS, Gemini Judge, or DeepEval.",
    )

    tab_run, tab_history, tab_dataset = st.tabs(
        ["Run Evaluation", "Evaluation History & Analytics", "Manage Dataset"]
    )

    # Load dataset options
    saved_files = list_saved_datasets()
    dataset_name = "sample_eval_dataset"
    active_samples: list[EvaluationSample] = []

    with tab_run:
        col_ds, col_fw, col_m = st.columns([1.3, 1.2, 1.1])
        with col_ds:
            ds_source = st.selectbox(
                "Evaluation Dataset Source",
                options=["Saved Dataset", "Upload JSON/CSV", "Recent Q&A History"],
            )
            if ds_source == "Saved Dataset" and saved_files:
                chosen_file = st.selectbox(
                    "Select Dataset File",
                    options=saved_files,
                    format_func=lambda p: p.name,
                )
                dataset_name = chosen_file.stem
                try:
                    active_samples = load_dataset_file(chosen_file)
                except Exception as exc:
                    st.error(f"Failed to load dataset: {exc}")
            elif ds_source == "Upload JSON/CSV":
                up = st.file_uploader("Upload Evaluation Dataset", type=["json", "csv"])
                if up:
                    dataset_name = up.name.rsplit(".", 1)[0]
                    try:
                        active_samples = load_dataset_bytes(up.name, up.getvalue())
                    except Exception as exc:
                        st.error(f"Invalid dataset file: {exc}")
            elif ds_source == "Recent Q&A History":
                qa_rows = pipeline.storage.list_qa_history(limit=25)
                if qa_rows:
                    dataset_name = "qa_history_snapshot"
                    active_samples = [
                        EvaluationSample(
                            sample_id=f"qa_{r['id']}",
                            question=r["question"],
                            ground_truth=r["answer"],
                            answer=r["answer"],
                            contexts=[c.get("text", "") for c in r.get("contexts", [])],
                        )
                        for r in qa_rows
                    ]
                    st.caption(
                        "Note: Q&A history uses recorded answers as reference proxy — upload a ground-truth dataset for Answer Correctness."
                    )
                else:
                    st.info("No Q&A history logged yet.")

        with col_fw:
            engine_options = [
                "Auto (RAGAS → Gemini Judge → Deterministic)",
                "Official RAGAS Library",
                "Gemini-as-Judge (5 RAGAS Metrics)",
                "Deterministic IR + Lexical Metrics",
            ]
            if is_deepeval_installed():
                engine_options.append("DeepEval (Optional 2nd Framework)")
            selected_engine = st.selectbox("Evaluation Engine", engine_options)
            pass_threshold = st.slider("Pass Threshold", 0.3, 0.95, 0.65, 0.05)

        with col_m:
            retrieval_method = st.selectbox(
                "Retrieval Pipeline",
                options=RETRIEVAL_METHODS,
                index=3,
            )
            top_k = st.number_input("Top-K Contexts", min_value=1, max_value=12, value=5)

        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            run_live_retrieval = st.checkbox(
                "Run live retrieval against uploaded papers",
                value=bool(pipeline.storage.list_chunks()),
                help="Disable if your dataset already includes pre-populated retrieved contexts.",
            )
        with c_opt2:
            gen_answers = st.checkbox(
                "Generate live answers with Gemini",
                value=pipeline.llm.is_configured and run_live_retrieval,
                disabled=not pipeline.llm.is_configured,
                help="Requires GEMINI_API_KEY to populate generated answers before scoring.",
            )

        if active_samples:
            st.caption(f"Loaded **{len(active_samples)}** evaluation sample(s) from `{dataset_name}`.")

        if st.button("Run Automated Evaluation", type="primary", disabled=not active_samples):
            progress = st.progress(0.0, text="Initializing evaluation...")
            try:
                samples_to_eval = active_samples
                if run_live_retrieval:
                    if not pipeline.storage.list_chunks():
                        st.error("Upload and process at least one PDF before running live retrieval.")
                        st.stop()
                    samples_to_eval = _prepare_samples_with_pipeline(
                        pipeline,
                        active_samples,
                        method=retrieval_method,
                        top_k=int(top_k),
                        generate_answers=gen_answers,
                        progress=progress,
                    )

                def _cb(frac: float, text: str) -> None:
                    progress.progress(min(1.0, 0.5 + 0.5 * frac), text=text)

                if selected_engine.startswith("DeepEval"):
                    evaluator = DeepEvalEvaluator(
                        llm_generator=pipeline.llm, threshold=float(pass_threshold)
                    )
                    report = evaluator.evaluate(samples_to_eval, progress_callback=_cb)
                else:
                    mode_map = {
                        "Auto (RAGAS → Gemini Judge → Deterministic)": "auto",
                        "Official RAGAS Library": "ragas",
                        "Gemini-as-Judge (5 RAGAS Metrics)": "gemini_judge",
                        "Deterministic IR + Lexical Metrics": "deterministic",
                    }
                    evaluator = RAGASEvaluator(
                        llm_generator=pipeline.llm,
                        embedding_manager=pipeline.embedding_manager,
                        pass_threshold=float(pass_threshold),
                    )
                    report = evaluator.evaluate(
                        samples_to_eval,
                        mode=mode_map[selected_engine],
                        progress_callback=_cb,
                    )

                pipeline.storage.save_evaluation(
                    run_id=report["run_id"],
                    framework=report["framework"],
                    retrieval_method=retrieval_method,
                    dataset_name=dataset_name,
                    num_samples=report["num_samples"],
                    summary=report["summary"],
                    details=report["details"],
                )
                st.session_state["latest_eval_report"] = report
                st.success(
                    f"Completed **{report['framework']}** evaluation across "
                    f"{report['num_samples']} sample(s)! Pass rate: {report['pass_rate'] * 100:.1f}%."
                )
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

        report = st.session_state.get("latest_eval_report")
        if report:
            st.divider()
            st.markdown(f"#### Results — {report['framework']} (`{report['run_id']}`)")
            s = report["summary"]
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                render_kpi_card("Faithfulness", _score_fmt(s.get("faithfulness")), accent=PALETTE["success"])
            with k2:
                render_kpi_card("Answer Relevancy", _score_fmt(s.get("answer_relevancy")), accent=PALETTE["primary"])
            with k3:
                render_kpi_card("Context Precision", _score_fmt(s.get("context_precision")), accent=PALETTE["purple"])
            with k4:
                render_kpi_card("Context Recall", _score_fmt(s.get("context_recall")), accent=PALETTE["accent"])
            with k5:
                render_kpi_card("Answer Correctness", _score_fmt(s.get("answer_correctness")), accent=PALETTE["warning"])

            # Bar + Radar charts
            ch1, ch2 = st.columns([1.2, 1.0])
            chart_items = [
                (k.replace("_", " ").title(), s.get(k))
                for k in CORE_METRIC_KEYS
                if isinstance(s.get(k), (int, float))
            ]
            if chart_items:
                labels, vals = zip(*chart_items)
                with ch1:
                    bar_df = pd.DataFrame({"Metric": labels, "Score": vals})
                    fig_bar = px.bar(
                        bar_df,
                        x="Metric",
                        y="Score",
                        color="Metric",
                        range_y=[0, 1.05],
                        title="Average Evaluation Scores",
                        text_auto=".3f",
                    )
                    fig_bar.update_layout(showlegend=False)
                    st.plotly_chart(style_plotly_fig(fig_bar, height=340), width='stretch')
                with ch2:
                    fig_radar = go.Figure(
                        go.Scatterpolar(
                            r=list(vals) + [vals[0]],
                            theta=list(labels) + [labels[0]],
                            fill="toself",
                            line=dict(color=PALETTE["primary"], width=2),
                            name=report["framework"],
                        )
                    )
                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                        title="RAG Quality Profile",
                    )
                    st.plotly_chart(style_plotly_fig(fig_radar, height=340), width='stretch')

            # Individual sample table
            st.markdown("##### Per-Sample Evaluation Scores")
            detail_rows = []
            for d in report["details"]:
                detail_rows.append(
                    {
                        "ID": d["sample_id"],
                        "Question": d["question"],
                        "Faithfulness": d.get("faithfulness"),
                        "Relevancy": d.get("answer_relevancy"),
                        "Ctx Precision": d.get("context_precision"),
                        "Ctx Recall": d.get("context_recall"),
                        "Correctness": d.get("answer_correctness"),
                        "Avg": d.get("avg_score"),
                        "Status": "PASS" if d.get("passed") else "FAIL",
                        "Notes": d.get("judge_reason", ""),
                    }
                )
            st.dataframe(pd.DataFrame(detail_rows), width='stretch', hide_index=True)

            failed = report.get("failed_cases") or []
            if failed:
                st.markdown(f"##### Failed Evaluation Cases ({len(failed)})")
                for fc in failed:
                    with st.expander(f"⚠️ {fc['sample_id']}: {fc['question'][:90]} (avg={fc.get('avg_score', 0):.2f})"):
                        st.markdown(f"**Ground Truth:** {fc['ground_truth']}")
                        st.markdown(f"**Generated Answer:** {fc.get('answer') or '_No answer generated_'}")
                        st.markdown(f"**Reason / Diagnostic:** {fc.get('judge_reason') or 'Below pass threshold'}")

            st.info(
                f"Optional 2nd Framework (**DeepEval**): "
                + ("Installed and available in the engine selector." if is_deepeval_installed() else "Not installed. Run `pip install deepeval` to enable.")
            )

    with tab_history:
        history = pipeline.storage.list_evaluations(limit=50)
        if not history:
            st.info("No evaluation runs saved yet.")
        else:
            hist_rows = []
            for h in history:
                sm = h["summary"]
                hist_rows.append(
                    {
                        "Run ID": h["run_id"],
                        "Date": h["created_at"],
                        "Engine": h["framework"],
                        "Method": h["retrieval_method"],
                        "Dataset": h["dataset_name"],
                        "Samples": h["num_samples"],
                        "Faithfulness": sm.get("faithfulness"),
                        "Relevancy": sm.get("answer_relevancy"),
                        "Ctx Precision": sm.get("context_precision"),
                        "Ctx Recall": sm.get("context_recall"),
                        "Correctness": sm.get("answer_correctness"),
                    }
                )
            hdf = pd.DataFrame(hist_rows)
            st.dataframe(hdf, width='stretch', hide_index=True)

            plot_cols = [
                c
                for c in ["Faithfulness", "Relevancy", "Ctx Precision", "Ctx Recall", "Correctness"]
                if hdf[c].notna().any()
            ]
            if plot_cols:
                fig_h = px.bar(
                    hdf.head(10).melt(
                        id_vars=["Run ID"], value_vars=plot_cols, var_name="Metric", value_name="Score"
                    ),
                    x="Run ID",
                    y="Score",
                    color="Metric",
                    barmode="group",
                    range_y=[0, 1.05],
                    title="Recent Evaluation Runs Comparison",
                )
                st.plotly_chart(style_plotly_fig(fig_h, height=340), width='stretch')

    with tab_dataset:
        st.markdown("##### Sample Evaluation Dataset Schema")
        st.caption(
            "Upload JSON or CSV files with columns: `question`, `ground_truth`, optional `answer`, `contexts`, `relevant_keywords`, `source_paper`."
        )
        if SAMPLE_DATASET_PATH.exists():
            sample_objs = load_dataset_file(SAMPLE_DATASET_PATH)
            st.dataframe(samples_to_dataframe(sample_objs), width='stretch', hide_index=True)
            st.download_button(
                "Download Sample Dataset (JSON)",
                data=SAMPLE_DATASET_PATH.read_text(encoding="utf-8"),
                file_name="sample_eval_dataset.json",
                mime="application/json",
            )
