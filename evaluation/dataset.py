"""Evaluation dataset management, validation, and JSON/CSV I/O."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import EVAL_DATA_DIR

SAMPLE_DATASET_PATH = EVAL_DATA_DIR / "sample_eval_dataset.json"


@dataclass
class EvaluationSample:
    """Single QA evaluation example."""

    question: str
    ground_truth: str
    answer: str = ""
    contexts: List[str] = field(default_factory=list)
    relevant_keywords: List[str] = field(default_factory=list)
    source_paper: str = ""
    sample_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "answer": self.answer,
            "contexts": self.contexts,
            "relevant_keywords": self.relevant_keywords,
            "source_paper": self.source_paper,
        }


def validate_samples(raw_items: List[Dict[str, Any]]) -> List[EvaluationSample]:
    """Validate and normalize raw dicts into EvaluationSample objects."""
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("Evaluation dataset must be a non-empty list of records.")

    samples: List[EvaluationSample] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Row {idx} must be a JSON object.")

        question = str(item.get("question") or item.get("user_input") or "").strip()
        ground_truth = str(
            item.get("ground_truth")
            or item.get("reference")
            or item.get("reference_answer")
            or ""
        ).strip()

        if not question:
            raise ValueError(f"Row {idx} is missing a non-empty 'question' field.")
        if not ground_truth:
            raise ValueError(f"Row {idx} is missing a non-empty 'ground_truth' field.")

        raw_contexts = item.get("contexts") or item.get("retrieved_contexts") or []
        if isinstance(raw_contexts, str):
            contexts = [c.strip() for c in raw_contexts.split("|||") if c.strip()]
        else:
            contexts = [str(c).strip() for c in raw_contexts if str(c).strip()]

        raw_kw = item.get("relevant_keywords") or []
        if isinstance(raw_kw, str):
            keywords = [k.strip() for k in raw_kw.split(",") if k.strip()]
        else:
            keywords = [str(k).strip() for k in raw_kw if str(k).strip()]

        samples.append(
            EvaluationSample(
                sample_id=str(item.get("sample_id") or f"eval_{idx:03d}"),
                question=question,
                ground_truth=ground_truth,
                answer=str(item.get("answer") or item.get("response") or "").strip(),
                contexts=contexts,
                relevant_keywords=keywords,
                source_paper=str(item.get("source_paper") or "").strip(),
            )
        )

    return samples


def load_dataset_file(path: Path | str) -> List[EvaluationSample]:
    """Load an evaluation dataset from JSON or CSV."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")

    if p.suffix.lower() == ".json":
        payload = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "samples" in payload:
            payload = payload["samples"]
        return validate_samples(payload)
    elif p.suffix.lower() == ".csv":
        df = pd.read_csv(p).fillna("")
        return validate_samples(df.to_dict(orient="records"))
    else:
        raise ValueError("Unsupported dataset format. Use JSON or CSV.")


def load_dataset_bytes(filename: str, data: bytes) -> List[EvaluationSample]:
    """Load and validate an uploaded evaluation dataset (JSON or CSV bytes)."""
    import io

    lower = filename.lower()
    if lower.endswith(".json"):
        payload = json.loads(data.decode("utf-8"))
        if isinstance(payload, dict) and "samples" in payload:
            payload = payload["samples"]
        return validate_samples(payload)
    elif lower.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(data)).fillna("")
        return validate_samples(df.to_dict(orient="records"))
    else:
        raise ValueError("Please upload a .json or .csv evaluation dataset.")


def save_dataset(
    samples: List[EvaluationSample],
    name: str,
    directory: Path = EVAL_DATA_DIR,
) -> Path:
    """Persist evaluation samples to a JSON file."""
    directory.mkdir(parents=True, exist_ok=True)
    safe_name = name if name.endswith(".json") else f"{name}.json"
    out_path = directory / safe_name
    payload = {
        "dataset_name": Path(safe_name).stem,
        "count": len(samples),
        "samples": [s.to_dict() for s in samples],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def list_saved_datasets(directory: Path = EVAL_DATA_DIR) -> List[Path]:
    """List available JSON/CSV evaluation datasets."""
    if not directory.exists():
        return []
    files = list(directory.glob("*.json")) + list(directory.glob("*.csv"))
    return sorted(files, key=lambda p: p.name.lower())


def samples_to_dataframe(samples: List[EvaluationSample]) -> pd.DataFrame:
    """Convert samples into a clean display DataFrame."""
    return pd.DataFrame(
        [
            {
                "ID": s.sample_id,
                "Question": s.question,
                "Reference Answer": s.ground_truth,
                "Source Paper": s.source_paper or "—",
                "Has Answer": bool(s.answer),
                "Contexts": len(s.contexts),
            }
            for s in samples
        ]
    )


def build_sample_eval_dataset(output_path: Optional[Path] = None) -> Path:
    """Create a realistic sample evaluation dataset aligned with classic RAG/LLM papers."""
    target = output_path or SAMPLE_DATASET_PATH
    samples = [
        EvaluationSample(
            sample_id="eval_001",
            question="What problem does the Transformer architecture solve compared to recurrent neural networks?",
            ground_truth=(
                "The Transformer eliminates recurrence and instead relies entirely on self-attention "
                "mechanisms, enabling significantly more parallelization during training and better "
                "modeling of long-range dependencies."
            ),
            relevant_keywords=["self-attention", "recurrence", "parallelization", "long-range"],
            source_paper="Attention Is All You Need",
        ),
        EvaluationSample(
            sample_id="eval_002",
            question="How is scaled dot-product attention mathematically computed?",
            ground_truth=(
                "Scaled dot-product attention computes softmax((Q K^T) / sqrt(d_k)) V, scaling the "
                "dot products by 1/sqrt(d_k) to prevent softmax saturation for large dimensions."
            ),
            relevant_keywords=["softmax", "sqrt", "d_k", "query", "key", "value"],
            source_paper="Attention Is All You Need",
        ),
        EvaluationSample(
            sample_id="eval_003",
            question="Why does Retrieval-Augmented Generation (RAG) reduce hallucination in language models?",
            ground_truth=(
                "RAG combines a parametric language model with a non-parametric external retrieval "
                "index so generated answers are grounded in retrieved evidence rather than relying "
                "solely on memorized model weights."
            ),
            relevant_keywords=["non-parametric", "retrieval", "grounded", "hallucination"],
            source_paper="Retrieval-Augmented Generation",
        ),
        EvaluationSample(
            sample_id="eval_004",
            question="What is the role of Reciprocal Rank Fusion (RRF) in hybrid search?",
            ground_truth=(
                "RRF combines ranked lists from multiple retrievers such as BM25 and dense vector "
                "search using 1 / (k + rank), improving robustness without needing raw score calibration."
            ),
            relevant_keywords=["reciprocal rank fusion", "bm25", "dense", "rank"],
            source_paper="Hybrid Retrieval",
        ),
        EvaluationSample(
            sample_id="eval_005",
            question="How do cross-encoder rerankers differ from bi-encoder embedding models?",
            ground_truth=(
                "Bi-encoders encode query and passage independently for fast vector search, whereas "
                "cross-encoders jointly process the query-passage pair with full cross-attention for "
                "higher relevance accuracy at greater computational cost."
            ),
            relevant_keywords=["bi-encoder", "cross-encoder", "cross-attention", "jointly"],
            source_paper="Cross-Encoder Reranking",
        ),
    ]
    return save_dataset(samples, target.name, directory=target.parent)
