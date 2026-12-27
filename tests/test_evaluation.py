"""Unit tests for evaluation dataset validation, IR/RAG metrics, and SQLite storage."""

from __future__ import annotations

from database.storage import AppStorage
from evaluation.dataset import (
    EvaluationSample,
    SAMPLE_DATASET_PATH,
    load_dataset_file,
    validate_samples,
)
from evaluation.metrics import (
    compute_answer_correctness,
    compute_context_precision,
    compute_context_recall,
    compute_faithfulness_heuristic,
    compute_mrr,
)
from evaluation.ragas_evaluator import RAGASEvaluator


def test_sample_eval_dataset_loads_cleanly():
    samples = load_dataset_file(SAMPLE_DATASET_PATH)
    assert len(samples) >= 5
    assert all(s.question and s.ground_truth for s in samples)


def test_validate_samples_rejects_missing_fields():
    try:
        validate_samples([{"question": "Only question, no GT"}])
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_ir_metrics_are_accurate_and_ranking_sensitive():
    gt = "The Transformer uses self-attention to eliminate recurrence and improve parallelization."
    good_ctx = "Transformers eliminate recurrence and rely on self-attention for better parallelization."
    noise_ctx = "We cooked pasta with tomatoes and basil for dinner."

    prec_top = compute_context_precision([good_ctx, noise_ctx], gt, ["self-attention", "recurrence"])
    prec_bot = compute_context_precision([noise_ctx, good_ctx], gt, ["self-attention", "recurrence"])
    assert prec_top > prec_bot
    assert prec_top == 1.0
    assert prec_bot == 0.5

    assert compute_mrr([noise_ctx, good_ctx], gt) == 0.5
    assert compute_context_recall([good_ctx], gt, ["self-attention", "recurrence"]) > 0.75


def test_faithfulness_and_correctness_metrics():
    ctx = ["Scaled dot-product attention divides by sqrt(d_k) before applying softmax."]
    faithful_ans = "Scaled dot-product attention divides by sqrt(d_k) before applying softmax [Source 1]."
    hallucinated_ans = "Cats evolved wings in 1998 and flew to Jupiter every Tuesday."

    assert compute_faithfulness_heuristic(faithful_ans, ctx) > compute_faithfulness_heuristic(
        hallucinated_ans, ctx
    )
    assert compute_answer_correctness(faithful_ans, ctx[0]) > 0.7


def test_ragas_evaluator_deterministic_mode_flags_failed_cases():
    samples = [
        EvaluationSample(
            sample_id="s_good",
            question="What is RRF?",
            ground_truth="RRF combines ranked lists from BM25 and dense search using 1/(k+rank).",
            answer="RRF combines ranked lists from BM25 and dense search using 1/(k+rank).",
            contexts=["RRF combines ranked lists from BM25 and dense search using 1/(k+rank)."],
            relevant_keywords=["bm25", "dense", "rank"],
        ),
        EvaluationSample(
            sample_id="s_bad",
            question="What is RRF?",
            ground_truth="RRF combines ranked lists from BM25 and dense search using 1/(k+rank).",
            answer="Unrelated hallucinated sentence about weather forecasts.",
            contexts=["Apples and oranges grow in orchards."],
            relevant_keywords=["bm25", "dense", "rank"],
        ),
    ]

    evaluator = RAGASEvaluator(pass_threshold=0.6)
    report = evaluator.evaluate(samples, mode="deterministic")

    assert report["num_samples"] == 2
    assert len(report["failed_cases"]) == 1
    assert report["failed_cases"][0]["sample_id"] == "s_bad"
    assert report["summary"]["context_precision"] == 0.5


def test_storage_roundtrip(tmp_path):
    store = AppStorage(db_path=tmp_path / "test.sqlite3")
    store.upsert_document(
        {
            "doc_id": "doc_1",
            "filename": "p1.pdf",
            "title": "Test Paper",
            "authors": "Alice",
            "subject": "",
            "keywords": "",
            "page_count": 3,
            "chunk_count": 0,
            "char_count": 1000,
            "file_size_bytes": 2048,
            "file_path": "/tmp/p1.pdf",
            "file_hash": "abc123",
            "chunk_size": 900,
            "chunk_overlap": 150,
        }
    )
    store.replace_document_chunks(
        "doc_1",
        [
            {
                "chunk_id": "c_1",
                "doc_id": "doc_1",
                "doc_title": "Test Paper",
                "filename": "p1.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": "Sample chunk content about RAG.",
            }
        ],
    )
    store.save_evaluation(
        run_id="r1",
        framework="Deterministic",
        retrieval_method="Hybrid RAG (RRF)",
        dataset_name="sample",
        num_samples=5,
        summary={"faithfulness": 0.88, "answer_relevancy": 0.82},
        details=[],
    )

    metrics = store.get_dashboard_metrics()
    assert metrics["total_papers"] == 1
    assert metrics["total_chunks"] == 1
    assert metrics["avg_faithfulness"] == 0.88
    assert store.delete_document("doc_1") is not None
    assert store.get_dashboard_metrics()["total_papers"] == 0
