"""Structured research paper analysis and multi-paper comparison workflows."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from modules.citation_manager import CitationManager
from modules.llm_generator import GeminiGenerator, NOT_FOUND_MESSAGE

ANALYSIS_TASKS: Dict[str, Dict[str, str]] = {
    "summary": {
        "label": "Research Paper Summarization",
        "query": "abstract introduction overview main contribution summary conclusion",
        "instruction": (
            "Write a comprehensive structured executive summary covering: "
            "(1) Problem Statement, (2) Core Approach, (3) Key Results, and (4) Significance. "
            "Cite exact sources [Source N] for every claim."
        ),
    },
    "objective": {
        "label": "Research Objective Extraction",
        "query": "research objective goal hypothesis motivation problem statement aims to",
        "instruction": (
            "Extract the primary and secondary research objectives, hypotheses, and research "
            "questions addressed by the paper. Present them as numbered points with [Source N] citations."
        ),
    },
    "methodology": {
        "label": "Methodology Explanation",
        "query": "methodology architecture proposed method framework pipeline formulation training",
        "instruction": (
            "Explain the proposed methodology step-by-step, including system architecture, "
            "mathematical or algorithmic workflow, training/optimization setup, and key design choices. "
            "Cite [Source N]."
        ),
    },
    "datasets": {
        "label": "Dataset Identification",
        "query": "dataset benchmark corpus evaluation data samples train test validation split",
        "instruction": (
            "Identify all datasets and benchmarks used. Return a Markdown table with columns: "
            "Dataset Name | Domain / Task | Size / Splits (if stated) | Source Citation. "
            "Do not invent missing counts."
        ),
    },
    "algorithms": {
        "label": "Algorithm & Model Identification",
        "query": "algorithm model baseline transformer neural network optimizer architecture hyperparameter",
        "instruction": (
            "List all proposed algorithms, model architectures, loss functions, and baseline methods "
            "mentioned in the context. Include key hyperparameters if stated and cite [Source N]."
        ),
    },
    "results": {
        "label": "Results & Findings Extraction",
        "query": "results findings experiment table accuracy f1 bleu rouge score outperforms ablation",
        "instruction": (
            "Extract quantitative results, ablation findings, and major experimental takeaways. "
            "Present numeric comparisons in a Markdown table where possible, with [Source N] citations."
        ),
    },
    "limitations": {
        "label": "Limitations Identification",
        "query": "limitation weakness drawback failure mode constraint assumption computational cost",
        "instruction": (
            "Identify all explicitly stated limitations, assumptions, failure modes, and trade-offs "
            "reported by the authors. Clearly state if none are explicitly reported. Cite [Source N]."
        ),
    },
    "future_work": {
        "label": "Future Research Directions",
        "query": "future work future direction extension open problem next step promising",
        "instruction": (
            "Extract future research directions, open problems, and proposed extensions mentioned "
            "by the authors. Cite [Source N]."
        ),
    },
}


class PaperAnalyzer:
    """Performs grounded analysis and multi-paper synthesis over retrieved chunks."""

    def __init__(self, llm_generator: GeminiGenerator) -> None:
        self.llm = llm_generator

    def analyze_paper(
        self,
        task_key: str,
        paper_title: str,
        chunks: List[Dict[str, Any]],
        max_context_chars: int = 28000,
    ) -> Dict[str, Any]:
        """Run one of the structured analysis tasks on a single paper's retrieved chunks."""
        if task_key not in ANALYSIS_TASKS:
            raise ValueError(f"Unknown analysis task: {task_key}")

        spec = ANALYSIS_TASKS[task_key]
        if not chunks:
            return {
                "task": task_key,
                "label": spec["label"],
                "content": NOT_FOUND_MESSAGE,
                "citations": [],
                "cited_sources": [],
                "latency_ms": 0.0,
            }

        context_text, citations = CitationManager.build_context_and_citations(
            chunks, max_context_chars=max_context_chars
        )

        system_instruction = (
            "You are a senior AI/ML research reviewer. Analyze the provided excerpts from a "
            "scientific paper using ONLY information explicitly present in the Context. "
            "Never fabricate numbers, datasets, or citations. Cite sources inline as [Source N]. "
            f"If the requested details are absent from the context, respond with: \"{NOT_FOUND_MESSAGE}\""
        )
        prompt = (
            f"Paper: {paper_title}\n"
            f"Analysis Task: {spec['label']}\n\n"
            f"Context:\n{context_text}\n\n"
            f"Instructions:\n{spec['instruction']}"
        )

        res = self.llm.generate_text(prompt=prompt, system_instruction=system_instruction)
        cited = CitationManager.extract_cited_sources(res["text"], citations)
        return {
            "task": task_key,
            "label": spec["label"],
            "content": res["text"],
            "citations": citations,
            "cited_sources": cited,
            "latency_ms": res["latency_ms"],
            "model": res["model"],
        }

    def compare_papers(
        self,
        papers_chunks: Dict[str, List[Dict[str, Any]]],
        focus_aspects: Optional[List[str]] = None,
        custom_question: Optional[str] = None,
        max_context_chars: int = 32000,
    ) -> Dict[str, Any]:
        """Generate a grounded comparative synthesis across 2 or more research papers."""
        if len(papers_chunks) < 2:
            raise ValueError("Please select at least two research papers to compare.")

        combined_chunks: List[Dict[str, Any]] = []
        per_paper_limit = max(3, max_context_chars // max(len(papers_chunks), 1))
        for title, chunks in papers_chunks.items():
            used = 0
            for c in chunks:
                item = dict(c)
                item.setdefault("doc_title", title)
                text_len = len(item.get("text", ""))
                if used + text_len > per_paper_limit and used > 0:
                    break
                combined_chunks.append(item)
                used += text_len

        context_text, citations = CitationManager.build_context_and_citations(
            combined_chunks, max_context_chars=max_context_chars
        )

        aspects = focus_aspects or [
            "Research Objective",
            "Methodology & Architecture",
            "Datasets & Benchmarks",
            "Key Quantitative Results",
            "Strengths",
            "Limitations",
            "Future Directions",
        ]
        aspect_list = ", ".join(aspects)
        paper_names = ", ".join(f'"{name}"' for name in papers_chunks.keys())

        system_instruction = (
            "You are a senior AI/ML scientist writing a rigorous comparative literature review. "
            "Compare papers strictly based on the provided Context excerpts. "
            "Do NOT invent metrics or details not present in the context; mark absent details as 'Not stated in retrieved context'. "
            "Cite claims inline with [Source N]."
        )

        extra = f"\nAdditional Comparison Question: {custom_question.strip()}\n" if custom_question and custom_question.strip() else ""
        prompt = (
            f"Papers to compare: {paper_names}\n"
            f"Comparison dimensions: {aspect_list}\n"
            f"{extra}\n"
            f"Context:\n{context_text}\n\n"
            "Output format:\n"
            "1. A concise **Executive Comparison** paragraph.\n"
            "2. A **Markdown Comparison Table** with columns for Aspect and each paper.\n"
            "3. **Key Similarities & Differences** (bullet points with [Source N]).\n"
            "4. **Recommendation / Best Fit** strictly grounded in the findings."
        )

        res = self.llm.generate_text(prompt=prompt, system_instruction=system_instruction)
        cited = CitationManager.extract_cited_sources(res["text"], citations)
        return {
            "content": res["text"],
            "citations": citations,
            "cited_sources": cited,
            "latency_ms": res["latency_ms"],
            "model": res["model"],
        }
