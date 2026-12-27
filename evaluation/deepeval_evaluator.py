"""Optional DeepEval evaluation wrapper using Google Gemini as the judge LLM."""

from __future__ import annotations

import uuid
from typing import Any, Callable, Dict, List, Optional

from config import logger
from evaluation.dataset import EvaluationSample
from evaluation.metrics import aggregate_metrics
from modules.llm_generator import GeminiGenerator

DEEPEVAL_METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]


def is_deepeval_installed() -> bool:
    try:
        import deepeval  # noqa: F401
        return True
    except Exception:
        return False


class DeepEvalEvaluator:
    """Runs DeepEval RAG metrics backed by Google Gemini."""

    def __init__(
        self,
        llm_generator: GeminiGenerator,
        threshold: float = 0.65,
    ) -> None:
        self.llm = llm_generator
        self.threshold = threshold

    def evaluate(
        self,
        samples: List[EvaluationSample],
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, Any]:
        if not is_deepeval_installed():
            raise RuntimeError(
                "DeepEval is not installed. Run `pip install deepeval` to enable "
                "this optional second evaluation framework."
            )
        if not self.llm.is_configured:
            raise RuntimeError("GEMINI_API_KEY is required to run DeepEval metrics.")
        if not samples:
            raise ValueError("No evaluation samples provided.")

        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
        )
        from deepeval.models.base_model import DeepEvalBaseLLM
        from deepeval.test_case import LLMTestCase

        llm_ref = self.llm

        class _GeminiDeepEvalLLM(DeepEvalBaseLLM):
            def load_model(self):
                return llm_ref

            def generate(self, prompt: str) -> str:
                return llm_ref.generate_text(
                    prompt=prompt, max_output_tokens=1500, store=False
                )["text"]

            async def a_generate(self, prompt: str) -> str:
                return self.generate(prompt)

            def get_model_name(self) -> str:
                return llm_ref.model_name

        judge_model = _GeminiDeepEvalLLM()
        metrics_map = {
            "faithfulness": FaithfulnessMetric(threshold=self.threshold, model=judge_model),
            "answer_relevancy": AnswerRelevancyMetric(threshold=self.threshold, model=judge_model),
            "context_precision": ContextualPrecisionMetric(threshold=self.threshold, model=judge_model),
            "context_recall": ContextualRecallMetric(threshold=self.threshold, model=judge_model),
        }

        details: List[Dict[str, Any]] = []
        for idx, s in enumerate(samples):
            if progress_callback:
                progress_callback(
                    idx / len(samples),
                    f"DeepEval scoring sample {idx + 1}/{len(samples)}...",
                )
            tc = LLMTestCase(
                input=s.question,
                actual_output=s.answer,
                expected_output=s.ground_truth,
                retrieval_context=s.contexts,
            )
            entry: Dict[str, Any] = {
                "sample_id": s.sample_id,
                "question": s.question,
                "ground_truth": s.ground_truth,
                "answer": s.answer,
                "contexts": s.contexts,
                "num_contexts": len(s.contexts),
            }
            reasons: List[str] = []
            for m_key, metric in metrics_map.items():
                try:
                    metric.measure(tc)
                    entry[m_key] = round(float(metric.score), 4)
                    if getattr(metric, "reason", None):
                        reasons.append(f"{m_key}: {metric.reason}")
                except Exception as exc:
                    logger.warning("DeepEval %s failed for %s: %s", m_key, s.sample_id, exc)
                    entry[m_key] = None
                    reasons.append(f"{m_key}: error ({exc})")

            numeric_vals = [entry[k] for k in DEEPEVAL_METRICS if isinstance(entry.get(k), (int, float))]
            avg = sum(numeric_vals) / len(numeric_vals) if numeric_vals else 0.0
            entry["avg_score"] = round(avg, 4)
            entry["passed"] = avg >= self.threshold
            entry["judge_reason"] = " | ".join(reasons[:2])
            details.append(entry)

        if progress_callback:
            progress_callback(1.0, "DeepEval run complete.")

        failed = [d for d in details if not d["passed"]]
        return {
            "run_id": f"deepeval_{uuid.uuid4().hex[:8]}",
            "framework": "DeepEval",
            "num_samples": len(samples),
            "summary": aggregate_metrics(details, DEEPEVAL_METRICS),
            "details": details,
            "failed_cases": failed,
            "pass_threshold": self.threshold,
            "pass_rate": round((len(samples) - len(failed)) / max(len(samples), 1), 4),
        }
