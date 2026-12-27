"""Automated RAG evaluation using RAGAS, Gemini-as-Judge, and deterministic IR metrics.

Every evaluation run transparently records which engine computed its scores so results
are always authentic and reproducible.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Callable, Dict, List, Optional

from config import logger
from evaluation.dataset import EvaluationSample
from evaluation.metrics import (
    aggregate_metrics,
    compute_answer_correctness,
    compute_answer_relevancy_heuristic,
    compute_context_precision,
    compute_context_recall,
    compute_faithfulness_heuristic,
)
from modules.llm_generator import GeminiGenerator

CORE_METRIC_KEYS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
]


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Safely parse a JSON object from an LLM response (handles code fences)."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.S)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


def _ragas_available() -> bool:
    try:
        import ragas  # noqa: F401
        return True
    except Exception:
        return False


def _evaluate_with_ragas_library(
    samples: List[EvaluationSample],
    llm: GeminiGenerator,
    embedding_manager: Any,
) -> Dict[str, Any]:
    """Run official RAGAS evaluation if `ragas` is installed and configured."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import (
        AnswerCorrectness,
        AnswerRelevancy,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
    )
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models.llms import LLM
    from langchain_core.callbacks import CallbackManagerForLLMRun

    class _GeminiLangChainLLM(LLM):
        @property
        def _llm_type(self) -> str:
            return "google-genai-interactions"

        def _call(
            self,
            prompt: str,
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> str:
            res = llm.generate_text(prompt=prompt, max_output_tokens=1500, store=False)
            return res["text"]

    class _STLangChainEmbeddings(Embeddings):
        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            arr = embedding_manager.embed_texts(texts, normalize=True)
            return arr.tolist()

        def embed_query(self, text: str) -> List[float]:
            arr = embedding_manager.embed_query(text, normalize=True)
            return arr[0].tolist()

    ragas_samples = [
        SingleTurnSample(
            user_input=s.question,
            response=s.answer,
            retrieved_contexts=s.contexts,
            reference=s.ground_truth,
        )
        for s in samples
    ]
    dataset = EvaluationDataset(samples=ragas_samples)
    evaluator_llm = LangchainLLMWrapper(_GeminiLangChainLLM())
    evaluator_emb = LangchainEmbeddingsWrapper(_STLangChainEmbeddings())

    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        AnswerCorrectness(),
    ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_emb,
        raise_exceptions=False,
    )
    df = result.to_pandas()

    rename_map = {
        "llm_context_precision_with_reference": "context_precision",
        "context_recall": "context_recall",
        "faithfulness": "faithfulness",
        "answer_relevancy": "answer_relevancy",
        "answer_correctness": "answer_correctness",
    }

    details: List[Dict[str, Any]] = []
    for idx, s in enumerate(samples):
        row = df.iloc[idx].to_dict() if idx < len(df) else {}
        entry: Dict[str, Any] = {
            "sample_id": s.sample_id,
            "question": s.question,
            "ground_truth": s.ground_truth,
            "answer": s.answer,
            "contexts": s.contexts,
            "num_contexts": len(s.contexts),
        }
        for src_col, dest_col in rename_map.items():
            val = row.get(src_col)
            try:
                fval = float(val)
                entry[dest_col] = None if fval != fval else round(max(0.0, min(1.0, fval)), 4)
            except (TypeError, ValueError):
                entry[dest_col] = None
        details.append(entry)

    return {
        "framework": "RAGAS",
        "details": details,
        "summary": aggregate_metrics(details, CORE_METRIC_KEYS),
    }


def _evaluate_sample_with_gemini_judge(
    sample: EvaluationSample,
    llm: GeminiGenerator,
) -> Dict[str, float]:
    """Use Gemini as a calibrated rubric judge returning [0, 1] scores for all 5 RAGAS metrics."""
    ctx_block = "\n\n".join(
        f"[Context {i}] {c[:1200]}" for i, c in enumerate(sample.contexts, start=1)
    ) or "(No contexts retrieved)"

    prompt = f"""Evaluate this RAG pipeline output rigorously on a 0.0 to 1.0 scale for each metric.

Question: {sample.question}
Reference Answer (Ground Truth): {sample.ground_truth}
Generated Answer: {sample.answer}
Retrieved Contexts:
{ctx_block}

Metric definitions:
- faithfulness: Fraction of claims in Generated Answer strictly supported by Retrieved Contexts.
- answer_relevancy: How directly and completely Generated Answer addresses the Question.
- context_precision: Whether the most relevant Retrieved Contexts are ranked near the top.
- context_recall: Fraction of information in Reference Answer present in Retrieved Contexts.
- answer_correctness: Semantic and factual agreement between Generated Answer and Reference Answer.

Respond ONLY with a valid JSON object matching this exact schema:
{{
  "faithfulness": 0.0,
  "answer_relevancy": 0.0,
  "context_precision": 0.0,
  "context_recall": 0.0,
  "answer_correctness": 0.0,
  "reason": "one short sentence explaining the lowest score"
}}"""

    res = llm.generate_text(
        prompt=prompt,
        system_instruction="You are an impartial RAG evaluation judge. Return only strict JSON.",
        max_output_tokens=512,
        store=False,
    )
    parsed = _extract_json_object(res["text"])
    out: Dict[str, Any] = {}
    for k in CORE_METRIC_KEYS:
        val = float(parsed.get(k, 0.0))
        out[k] = round(max(0.0, min(1.0, val)), 4)
    out["judge_reason"] = str(parsed.get("reason") or "").strip()
    return out


class RAGASEvaluator:
    """Runs automated RAGAS (or Gemini-Judge / Deterministic IR) evaluation."""

    def __init__(
        self,
        llm_generator: Optional[GeminiGenerator] = None,
        embedding_manager: Any = None,
        pass_threshold: float = 0.65,
    ) -> None:
        self.llm = llm_generator
        self.embedding_manager = embedding_manager
        self.pass_threshold = pass_threshold

    def evaluate(
        self,
        samples: List[EvaluationSample],
        mode: str = "auto",
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, Any]:
        """Evaluate samples using the requested engine.

        Modes:
          - "auto": tries official RAGAS library (if installed + Gemini key), then Gemini Judge, then Deterministic IR.
          - "ragas": requires `ragas` package + Gemini key.
          - "gemini_judge": requires Gemini key.
          - "deterministic": fast, offline IR & lexical/embedding metrics.
        """
        if not samples:
            raise ValueError("No evaluation samples provided.")

        run_id = f"eval_{uuid.uuid4().hex[:10]}"
        has_key = self.llm is not None and self.llm.is_configured
        has_ragas = _ragas_available()

        chosen_mode = mode
        if mode == "auto":
            if has_ragas and has_key:
                chosen_mode = "ragas"
            elif has_key:
                chosen_mode = "gemini_judge"
            else:
                chosen_mode = "deterministic"

        if chosen_mode == "ragas":
            if not has_ragas:
                raise RuntimeError(
                    "The `ragas` package is not installed. Run `pip install ragas datasets` "
                    "or switch the evaluation mode to Gemini Judge / Deterministic."
                )
            if not has_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is required to run RAGAS LLM-based metrics."
                )
            if progress_callback:
                progress_callback(0.2, "Running official RAGAS evaluation pipeline...")
            try:
                out = _evaluate_with_ragas_library(samples, self.llm, self.embedding_manager)
            except Exception as exc:
                logger.exception("RAGAS execution failed")
                raise RuntimeError(f"RAGAS evaluation failed: {exc}") from exc
            framework_label = out["framework"]
            details = out["details"]
            summary = out["summary"]
        elif chosen_mode == "gemini_judge":
            if not has_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is required to run Gemini-as-Judge evaluation."
                )
            details = []
            for idx, s in enumerate(samples):
                if progress_callback:
                    progress_callback(
                        idx / len(samples),
                        f"Judging sample {idx + 1}/{len(samples)} with Gemini...",
                    )
                try:
                    scores = _evaluate_sample_with_gemini_judge(s, self.llm)
                    entry = {
                        "sample_id": s.sample_id,
                        "question": s.question,
                        "ground_truth": s.ground_truth,
                        "answer": s.answer,
                        "contexts": s.contexts,
                        "num_contexts": len(s.contexts),
                        **scores,
                    }
                except Exception as exc:
                    logger.warning("Gemini judge failed for %s: %s", s.sample_id, exc)
                    entry = {
                        "sample_id": s.sample_id,
                        "question": s.question,
                        "ground_truth": s.ground_truth,
                        "answer": s.answer,
                        "contexts": s.contexts,
                        "num_contexts": len(s.contexts),
                        **{k: None for k in CORE_METRIC_KEYS},
                        "judge_reason": f"Error: {exc}",
                    }
                details.append(entry)
            framework_label = "RAGAS Metrics (Gemini Judge)"
            summary = aggregate_metrics(details, CORE_METRIC_KEYS)
        else:
            details = []
            for idx, s in enumerate(samples):
                if progress_callback:
                    progress_callback(
                        idx / len(samples),
                        f"Computing deterministic metrics for sample {idx + 1}/{len(samples)}...",
                    )
                c_prec = compute_context_precision(s.contexts, s.ground_truth, s.relevant_keywords)
                c_rec = compute_context_recall(s.contexts, s.ground_truth, s.relevant_keywords)
                faith = compute_faithfulness_heuristic(s.answer, s.contexts) if s.answer else None
                rel = (
                    compute_answer_relevancy_heuristic(s.question, s.answer, self.embedding_manager)
                    if s.answer
                    else None
                )
                corr = (
                    compute_answer_correctness(s.answer, s.ground_truth, self.embedding_manager)
                    if s.answer
                    else None
                )
                details.append(
                    {
                        "sample_id": s.sample_id,
                        "question": s.question,
                        "ground_truth": s.ground_truth,
                        "answer": s.answer,
                        "contexts": s.contexts,
                        "num_contexts": len(s.contexts),
                        "faithfulness": round(faith, 4) if faith is not None else None,
                        "answer_relevancy": round(rel, 4) if rel is not None else None,
                        "context_precision": round(c_prec, 4),
                        "context_recall": round(c_rec, 4),
                        "answer_correctness": round(corr, 4) if corr is not None else None,
                        "judge_reason": "Computed via deterministic IR & lexical/embedding metrics.",
                    }
                )
            framework_label = "Deterministic IR + Lexical Metrics"
            summary = aggregate_metrics(details, CORE_METRIC_KEYS)

        failed_cases = []
        for d in details:
            numeric_scores = [
                d[k] for k in CORE_METRIC_KEYS if isinstance(d.get(k), (int, float))
            ]
            avg = sum(numeric_scores) / len(numeric_scores) if numeric_scores else 0.0
            d["avg_score"] = round(avg, 4)
            d["passed"] = avg >= self.pass_threshold
            if not d["passed"]:
                failed_cases.append(d)

        if progress_callback:
            progress_callback(1.0, "Evaluation complete.")

        return {
            "run_id": run_id,
            "framework": framework_label,
            "num_samples": len(samples),
            "summary": summary,
            "details": details,
            "failed_cases": failed_cases,
            "pass_threshold": self.pass_threshold,
            "pass_rate": round(
                (len(samples) - len(failed_cases)) / max(len(samples), 1), 4
            ),
        }
