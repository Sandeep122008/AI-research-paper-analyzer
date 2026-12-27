"""Google Gemini API answer generation module using the current google-genai SDK."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_OUTPUT_TOKENS,
    get_gemini_api_key,
    logger,
)
from modules.citation_manager import CitationManager

NOT_FOUND_MESSAGE = (
    "The answer was not found in the uploaded research papers."
)

RAG_SYSTEM_INSTRUCTION = f"""You are a rigorous AI Research Assistant analyzing uploaded scientific research papers.

STRICT GROUNDING RULES:
1. Answer the user's question using ONLY the facts explicitly stated in the provided Context sources.
2. NEVER invent, speculate, or pull in external claims not supported by the Context.
3. Cite every key claim inline using its exact source marker, e.g. [Source 1], [Source 2].
4. When multiple sources support a claim, cite all relevant markers, e.g. [Source 1][Source 3].
5. If the Context does not contain enough information to answer the question, respond clearly with:
   "{NOT_FOUND_MESSAGE}"
   and briefly mention what relevant information (if any) is missing.
6. Be precise, technical, well-structured, and concise. Use bullet points or tables when helpful."""


class GeminiLLMError(RuntimeError):
    """Raised when the Gemini API cannot be configured or fails during generation."""


class GeminiGenerator:
    """Wrapper around Google GenAI Interactions API (`client.interactions.create`)."""

    def __init__(
        self,
        model_name: str = DEFAULT_GEMINI_MODEL,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        api_key: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.max_output_tokens = max_output_tokens
        self._explicit_api_key = api_key
        self._client = None

    def _resolve_api_key(self) -> Optional[str]:
        if self._explicit_api_key and self._explicit_api_key.strip():
            return self._explicit_api_key.strip()
        return get_gemini_api_key()

    @property
    def is_configured(self) -> bool:
        return bool(self._resolve_api_key())

    def _get_client(self):
        api_key = self._resolve_api_key()
        if not api_key:
            raise GeminiLLMError(
                "GEMINI_API_KEY is not configured. Set it in your .env file or "
                "environment variables (or enter it temporarily in Settings)."
            )
        if self._client is None:
            from google import genai

            # Ensure SDK picks up key cleanly without ever logging it
            self._client = genai.Client(api_key=api_key)
        return self._client

    def reset_client(self, api_key: Optional[str] = None) -> None:
        """Reset cached client (e.g. after updating model or API key in Settings)."""
        if api_key is not None:
            self._explicit_api_key = api_key
        self._client = None

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        store: bool = False,
    ) -> Dict[str, Any]:
        """Call Gemini Interactions API and return text plus latency metadata."""
        start = time.perf_counter()
        client = self._get_client()
        tokens = int(max_output_tokens or self.max_output_tokens)

        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "input": prompt,
            "store": store,
            "generation_config": {
                "max_output_tokens": tokens,
            },
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        try:
            interaction = client.interactions.create(**kwargs)
            text = (getattr(interaction, "output_text", None) or "").strip()
            if not text:
                raise GeminiLLMError("Gemini returned an empty response.")
            latency_ms = (time.perf_counter() - start) * 1000.0
            return {
                "text": text,
                "model": self.model_name,
                "latency_ms": latency_ms,
                "interaction_id": getattr(interaction, "id", None),
            }
        except GeminiLLMError:
            raise
        except Exception as exc:
            logger.exception("Gemini API request failed (model=%s)", self.model_name)
            raise GeminiLLMError(f"Gemini API request failed: {exc}") from exc

    def answer_with_context(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
        max_context_chars: int = 24000,
    ) -> Dict[str, Any]:
        """Generate a strictly grounded answer with inline source citations."""
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not retrieved_chunks:
            return {
                "answer": NOT_FOUND_MESSAGE,
                "citations": [],
                "cited_sources": [],
                "context_text": "",
                "model": self.model_name,
                "latency_ms": 0.0,
                "grounded": False,
            }

        context_text, citations = CitationManager.build_context_and_citations(
            retrieved_chunks, max_context_chars=max_context_chars
        )

        if not context_text:
            return {
                "answer": NOT_FOUND_MESSAGE,
                "citations": [],
                "cited_sources": [],
                "context_text": "",
                "model": self.model_name,
                "latency_ms": 0.0,
                "grounded": False,
            }

        prompt = (
            f"Context from uploaded research papers:\n\n"
            f"{context_text}\n\n"
            f"---\n\n"
            f"User Question: {question.strip()}\n\n"
            f"Instructions: Provide a clear, accurate, strictly context-grounded answer "
            f"citing sources like [Source 1], [Source 2]. If the answer is not in the "
            f"context, say: \"{NOT_FOUND_MESSAGE}\""
        )

        result = self.generate_text(
            prompt=prompt,
            system_instruction=RAG_SYSTEM_INSTRUCTION,
        )
        answer_text = result["text"]
        cited = CitationManager.extract_cited_sources(answer_text, citations)

        return {
            "answer": answer_text,
            "citations": citations,
            "cited_sources": cited,
            "context_text": context_text,
            "model": result["model"],
            "latency_ms": result["latency_ms"],
            "grounded": NOT_FOUND_MESSAGE.lower() not in answer_text.lower(),
        }

    def test_connection(self) -> Dict[str, Any]:
        """Lightweight connectivity test (does not log key)."""
        try:
            res = self.generate_text(
                prompt="Reply with exact text: OK",
                max_output_tokens=32,
                store=False,
            )
            return {"ok": True, "model": res["model"], "latency_ms": res["latency_ms"]}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
