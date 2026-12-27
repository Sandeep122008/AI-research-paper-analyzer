"""Real, deterministic IR and answer-quality metrics (no fabricated scores).

These metrics serve two roles:
1. Fast, reproducible IR evaluation (Context Precision, Context Recall, Hit Rate, MRR)
   during retrieval comparisons without incurring extra LLM cost per chunk.
2. Transparent lexical/semantic scoring helpers when optional LLM judge frameworks
   (RAGAS / DeepEval) are not installed or when running in offline verification mode.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from modules.bm25_retriever import tokenize_scientific_text


def _token_set(text: str) -> set[str]:
    return set(tokenize_scientific_text(text))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _token_f1(prediction: str, reference: str) -> float:
    pred_toks = tokenize_scientific_text(prediction)
    ref_toks = tokenize_scientific_text(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    from collections import Counter

    common = Counter(pred_toks) & Counter(ref_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(ref_toks)
    return 2 * precision * recall / (precision + recall)


def _split_sentences(text: str) -> List[str]:
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if len(p.strip().split()) >= 3]


def _chunk_relevance_flag(
    chunk_text: str,
    ground_truth: str,
    relevant_keywords: Optional[Sequence[str]] = None,
    threshold: float = 0.25,
) -> bool:
    """Determine if a retrieved chunk meaningfully supports the reference answer."""
    chunk_lower = chunk_text.lower()
    chunk_tokens = _token_set(chunk_text)
    if not chunk_tokens:
        return False

    if relevant_keywords:
        hits = sum(1 for kw in relevant_keywords if kw.lower() in chunk_lower)
        if hits >= max(1, math.ceil(len(relevant_keywords) * 0.4)):
            return True

    gt_tokens = _token_set(ground_truth)
    if not gt_tokens:
        return False
    coverage = len(chunk_tokens & gt_tokens) / len(gt_tokens)
    return coverage >= threshold


def compute_context_precision(
    contexts: Sequence[str],
    ground_truth: str,
    relevant_keywords: Optional[Sequence[str]] = None,
) -> float:
    """Average Precision@K over retrieved contexts (ranking-sensitive)."""
    if not contexts:
        return 0.0
    relevant_flags = [
        _chunk_relevance_flag(ctx, ground_truth, relevant_keywords)
        for ctx in contexts
    ]
    num_relevant = 0
    prec_sum = 0.0
    for rank, is_rel in enumerate(relevant_flags, start=1):
        if is_rel:
            num_relevant += 1
            prec_sum += num_relevant / rank
    return prec_sum / num_relevant if num_relevant > 0 else 0.0


def compute_context_recall(
    contexts: Sequence[str],
    ground_truth: str,
    relevant_keywords: Optional[Sequence[str]] = None,
) -> float:
    """Fraction of reference-answer statements/tokens supported by retrieved contexts."""
    if not contexts or not ground_truth:
        return 0.0

    combined_text = "\n".join(contexts)
    combined_lower = combined_text.lower()
    combined_tokens = _token_set(combined_text)

    if relevant_keywords:
        kw_hits = sum(1 for kw in relevant_keywords if kw.lower() in combined_lower)
        kw_recall = kw_hits / len(relevant_keywords)
    else:
        kw_recall = None

    gt_tokens = _token_set(ground_truth)
    tok_recall = (len(gt_tokens & combined_tokens) / len(gt_tokens)) if gt_tokens else 0.0

    if kw_recall is not None:
        return float(0.5 * kw_recall + 0.5 * tok_recall)
    return float(tok_recall)


def compute_mrr(
    contexts: Sequence[str],
    ground_truth: str,
    relevant_keywords: Optional[Sequence[str]] = None,
) -> float:
    """Mean Reciprocal Rank for a single query."""
    for rank, ctx in enumerate(contexts, start=1):
        if _chunk_relevance_flag(ctx, ground_truth, relevant_keywords):
            return 1.0 / rank
    return 0.0


def compute_hit_rate(
    contexts: Sequence[str],
    ground_truth: str,
    relevant_keywords: Optional[Sequence[str]] = None,
) -> float:
    return 1.0 if compute_mrr(contexts, ground_truth, relevant_keywords) > 0 else 0.0


def compute_faithfulness_heuristic(answer: str, contexts: Sequence[str]) -> float:
    """Fraction of answer sentences lexically grounded in the retrieved contexts."""
    if not answer or not contexts:
        return 0.0
    if "not found in the uploaded research papers" in answer.lower():
        return 1.0
    sentences = _split_sentences(answer)
    if not sentences:
        return 0.0
    ctx_tokens = _token_set(" ".join(contexts))
    supported = 0
    for sent in sentences:
        # Remove bracketed citations like [Source 1] before checking grounding
        cleaned = re.sub(r"\[(?:Source\s*)?\d+\]", "", sent, flags=re.I)
        s_tokens = _token_set(cleaned)
        if not s_tokens:
            supported += 1
            continue
        overlap = len(s_tokens & ctx_tokens) / len(s_tokens)
        if overlap >= 0.35:
            supported += 1
    return supported / len(sentences)


def compute_answer_relevancy_heuristic(
    question: str,
    answer: str,
    embedding_manager: Any = None,
) -> float:
    """Compute question-answer relevancy using embeddings when available, else lexical."""
    if not question or not answer:
        return 0.0
    if embedding_manager is not None:
        try:
            vecs = embedding_manager.embed_texts([question, answer], normalize=True)
            if vecs.shape[0] == 2:
                score = float(np.dot(vecs[0], vecs[1]))
                return max(0.0, min(1.0, score))
        except Exception:
            pass
    q_tokens = _token_set(question)
    a_tokens = _token_set(answer)
    if not q_tokens or not a_tokens:
        return 0.0
    overlap = len(q_tokens & a_tokens) / len(q_tokens)
    return max(0.0, min(1.0, overlap))


def compute_answer_correctness(
    answer: str,
    ground_truth: str,
    embedding_manager: Any = None,
) -> float:
    """Combine token-level F1 and semantic cosine similarity (when embedder available)."""
    if not answer or not ground_truth:
        return 0.0
    f1 = _token_f1(answer, ground_truth)
    if embedding_manager is not None:
        try:
            vecs = embedding_manager.embed_texts([answer, ground_truth], normalize=True)
            if vecs.shape[0] == 2:
                sem = max(0.0, min(1.0, float(np.dot(vecs[0], vecs[1]))))
                return float(0.65 * sem + 0.35 * f1)
        except Exception:
            pass
    return float(f1)


def aggregate_metrics(
    rows: List[Dict[str, Any]],
    metric_keys: Sequence[str],
) -> Dict[str, Optional[float]]:
    """Compute mean score per metric ignoring None/NaN values."""
    summary: Dict[str, Optional[float]] = {}
    for key in metric_keys:
        vals = [
            float(r[key])
            for r in rows
            if isinstance(r.get(key), (int, float)) and not math.isnan(float(r[key]))
        ]
        summary[key] = round(sum(vals) / len(vals), 4) if vals else None
    return summary
