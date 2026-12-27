"""Citation formatting, context numbering, and provenance tracking."""

from __future__ import annotations

import re
from typing import Any, Dict, List


class CitationManager:
    """Formats retrieved chunks into numbered citation blocks and extracts referenced sources."""

    @staticmethod
    def build_context_and_citations(
        chunks: List[Dict[str, Any]],
        max_context_chars: int = 24000,
    ) -> tuple[str, List[Dict[str, Any]]]:
        """Build an LLM-ready numbered context string and matching citation metadata list."""
        context_blocks: List[str] = []
        citations: List[Dict[str, Any]] = []
        used_chars = 0

        for idx, chunk in enumerate(chunks, start=1):
            text = (chunk.get("text") or "").strip()
            if not text:
                continue

            doc_title = chunk.get("doc_title") or chunk.get("filename") or "Unknown Paper"
            filename = chunk.get("filename") or doc_title
            page_num = int(chunk.get("page_number") or 1)
            score = chunk.get("rerank_score")
            if score is None:
                score = chunk.get("rrf_score")
            if score is None:
                score = chunk.get("score")

            block = (
                f"[Source {idx}] Paper: {doc_title} | File: {filename} | Page: {page_num}\n"
                f"{text}"
            )
            if used_chars + len(block) > max_context_chars and context_blocks:
                break

            context_blocks.append(block)
            used_chars += len(block)
            citations.append(
                {
                    "source_num": idx,
                    "label": f"[{doc_title}, p. {page_num}]",
                    "doc_id": chunk.get("doc_id", ""),
                    "doc_title": doc_title,
                    "filename": filename,
                    "page_number": page_num,
                    "chunk_id": chunk.get("chunk_id", ""),
                    "score": round(float(score), 4) if isinstance(score, (int, float)) else None,
                    "excerpt": text[:320] + ("..." if len(text) > 320 else ""),
                }
            )

        return "\n\n---\n\n".join(context_blocks), citations

    @staticmethod
    def extract_cited_sources(
        answer_text: str, citations: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Identify which source citations were explicitly referenced in the generated answer."""
        if not answer_text or not citations:
            return []

        found_nums = {
            int(match)
            for match in re.findall(r"\[(?:Source\s*)?(\d+)\]", answer_text, flags=re.IGNORECASE)
        }
        matched: List[Dict[str, Any]] = []
        for cit in citations:
            num = cit.get("source_num")
            page_str = f"p. {cit.get('page_number')}"
            title_snippet = (cit.get("doc_title") or "")[:24].lower()
            if (
                num in found_nums
                or (title_snippet and title_snippet in answer_text.lower() and page_str.lower() in answer_text.lower())
            ):
                matched.append(cit)

        return matched

    @staticmethod
    def format_citations_markdown(citations: List[Dict[str, Any]]) -> str:
        """Render a clean markdown citation list."""
        if not citations:
            return "_No citations available._"
        lines = []
        for c in citations:
            score_str = f" (score: `{c['score']:.4f}`)" if c.get("score") is not None else ""
            lines.append(
                f"- **[Source {c['source_num']}]** {c['doc_title']} — Page {c['page_number']} "
                f"(`{c['filename']}`){score_str}"
            )
        return "\n".join(lines)
