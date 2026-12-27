"""Central configuration for AI Research Paper Analyzer.

Loads settings from environment variables (.env) with sensible defaults.
API keys are never hardcoded or exposed in frontend code.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

# Directory paths
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploaded_papers"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DATA_DIR = DATA_DIR / "evaluation_dataset"
INDEX_DIR = PROCESSED_DIR / "indexes"
DB_PATH = PROCESSED_DIR / "app_state.sqlite3"
LOG_DIR = PROCESSED_DIR / "logs"

for _dir in (UPLOAD_DIR, PROCESSED_DIR, EVAL_DATA_DIR, INDEX_DIR, LOG_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

ALLOWED_UPLOAD_EXTENSIONS = {".pdf"}
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))

# Default models (modern Gemini API models only)
AVAILABLE_GEMINI_MODELS: List[str] = [
    "gemini-helium",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-helium")
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Chunking defaults
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval defaults
DEFAULT_DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "10"))
DEFAULT_SPARSE_TOP_K = int(os.getenv("SPARSE_TOP_K", "10"))
DEFAULT_HYBRID_TOP_K = int(os.getenv("HYBRID_TOP_K", "12"))
DEFAULT_RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))
DEFAULT_RRF_K = int(os.getenv("RRF_K", "60"))

# Generation defaults
DEFAULT_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
DEFAULT_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "2048"))

# Retrieval strategy identifiers
RETRIEVAL_METHODS = [
    "Vector RAG (Dense)",
    "BM25 (Sparse)",
    "Hybrid RAG (RRF)",
    "Hybrid RAG + Reranker",
]


@dataclass
class AppSettings:
    """Mutable runtime settings persisted via SQLite or session state."""

    gemini_model: str = DEFAULT_GEMINI_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    reranker_model: str = DEFAULT_RERANKER_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    dense_top_k: int = DEFAULT_DENSE_TOP_K
    sparse_top_k: int = DEFAULT_SPARSE_TOP_K
    hybrid_top_k: int = DEFAULT_HYBRID_TOP_K
    rerank_top_k: int = DEFAULT_RERANK_TOP_K
    rrf_k: int = DEFAULT_RRF_K
    temperature: float = DEFAULT_TEMPERATURE
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    retrieval_method: str = "Hybrid RAG + Reranker"
    available_models: List[str] = field(
        default_factory=lambda: list(AVAILABLE_GEMINI_MODELS)
    )


def get_gemini_api_key() -> str | None:
    """Return Gemini API key from environment or Streamlit secrets without logging it."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        try:
            import streamlit as st

            if hasattr(st, "secrets"):
                key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        except Exception:
            key = None
    if key and isinstance(key, str) and key.strip() and "your_" not in key.lower():
        return key.strip()
    return None


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure structured application logging to console and file."""
    log_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    logger = logging.getLogger("research_paper_analyzer")
    if logger.handlers:
        return logger

    logger.setLevel(log_level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        file_handler = logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Proceed with console logging only if file handler fails.
        pass

    logger.propagate = False
    return logger


logger = configure_logging()
