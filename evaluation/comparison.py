"""Experimental benchmark comparing all 4 retrieval strategies on real data."""

from __future__ import annotations

import uuid
from typing import Any, Callable, Dict, List, Optional

from config import RETRIEVAL_METHODS
from evaluation.dataset import EvaluationSample
from evaluation.metrics import (
    compute_answer_relevancy_heuristic,
    compute_context_precision,
    compute_context_recall,
    compute_faithfulness_heuristic,
    compute_hit_rate,
    compute_mrr,
)


def run_retrieval_comparison(
    pipeline: Any,
    samples: List[EvaluationSample],
    methods: Optional[List[str]] = None,
    top_k: int = 5,
    generate_answers: bool = False,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Benchmark retrieval strategies on real uploaded papers and evaluation queries.

    Never fabricates scores. If `generate_answers=True` and Gemini API is configured,
    it also generates answers per method and scores faithfulness & answer relevancy.
    """
    chosen_methods = methods or list(RETRIEVAL_METHODS)
    if not samples:
        raise ValueError("Evaluation dataset is empty.")
    if not pipeline.storage.list_chunks():
        raise ValueError("Upload and process at least one PDF before running a comparison.")

    total_steps = len(chosen_methods) * len(samples)
    step = 0
    results: List[Dict[str, Any]] = []
    per_method_samples: Dict[str, List[Dict[str, Any]]] = {}

    use_llm = bool(generate_answers and pipeline.llm.is_configured)

    for method in chosen_methods:
        precisions: List[float] = []
        recalls: List[float] = []
        mrrs: List[float] = []
        hit_rates: List[float] = []
        latencies: List[float] = []
        faithfulness_scores: List[float] = []
        relevancy_scores: List[float] = []
        method_rows: List[Dict[str, Any]] = []

        for sample in samples:
            step += 1
            if progress_callback:
                progress_callback(
                    step / max(total_steps, 1),
                    f"Evaluating {method} — question {sample.sample_id}...",
                )

            ret = pipeline.retrieve(
                query=sample.question,
                method=method,
                rerank_top_k=top_k,
            )
            chunks = ret["results"]
            contexts = [c.get("text", "") for c in chunks]
            lat_ms = float(ret["latency_ms"])

            c_prec = compute_context_precision(
                contexts, sample.ground_truth, sample.relevant_keywords
            )
            c_rec = compute_context_recall(
                contexts, sample.ground_truth, sample.relevant_keywords
            )
            mrr = compute_mrr(contexts, sample.ground_truth, sample.relevant_keywords)
            hit = compute_hit_rate(contexts, sample.ground_truth, sample.relevant_keywords)

            answer_text = ""
            faith = None
            ans_rel = None

            if use_llm:
                gen = pipeline.llm.answer_with_context(sample.question, chunks)
                answer_text = gen["answer"]
                lat_ms += float(gen["latency_ms"])
                faith = compute_faithfulness_heuristic(answer_text, contexts)
                ans_rel = compute_answer_relevancy_heuristic(
                    sample.question, answer_text, pipeline.embedding_manager
                )
                faithfulness_scores.append(faith)
                relevancy_scores.append(ans_rel)

            precisions.append(c_prec)
            recalls.append(c_rec)
            mrrs.append(mrr)
            hit_rates.append(hit)
            latencies.append(lat_ms)

            method_rows.append(
                {
                    "sample_id": sample.sample_id,
                    "question": sample.question,
                    "context_precision": round(c_prec, 4),
                    "context_recall": round(c_rec, 4),
                    "mrr": round(mrr, 4),
                    "hit_rate": round(hit, 4),
                    "faithfulness": round(faith, 4) if faith is not None else None,
                    "answer_relevancy": round(ans_rel, 4) if ans_rel is not None else None,
                    "latency_ms": round(lat_ms, 2),
                    "num_chunks": len(chunks),
                    "answer": answer_text,
                }
            )

        n = max(len(samples), 1)
        avg_prec = sum(precisions) / n
        avg_rec = sum(recalls) / n
        avg_mrr = sum(mrrs) / n
        avg_hit = sum(hit_rates) / n
        avg_lat = sum(latencies) / n

        results.append(
            {
                "method": method,
                "context_precision": round(avg_prec, 4),
                "context_recall": round(avg_rec, 4),
                "retrieval_relevance": round((avg_prec + avg_rec + avg_mrr) / 3.0, 4),
                "mrr": round(avg_mrr, 4),
                "hit_rate": round(avg_hit, 4),
                "faithfulness": (
                    round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
                    if faithfulness_scores
                    else None
                ),
                "answer_relevancy": (
                    round(sum(relevancy_scores) / len(relevancy_scores), 4)
                    if relevancy_scores
                    else None
                ),
                "avg_latency_ms": round(avg_lat, 2),
                "num_samples": len(samples),
                "used_llm": use_llm,
            }
        )
        per_method_samples[method] = method_rows

    # Optionally save summary in database
    comparison_id = f"cmp_{uuid.uuid4().hex[:8]}"
    if progress_callback:
        progress_callback(1.0, "Comparison complete.")

    return {
        "comparison_id": comparison_id,
        "results": results,
        "details_by_method": per_method_samples,
        "used_llm": use_llm,
    }
