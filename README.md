# AI Research Paper Analyzer Using Hybrid RAG & Automated Evaluation

A production-style, modular AI/ML engineering application that lets users upload multiple research papers in PDF format, run **Hybrid RAG** (FAISS Dense Vector Search + BM25 Keyword Search + Reciprocal Rank Fusion + Cross-Encoder Reranking), generate citation-grounded answers using the **Google Gemini API** (`google-genai` SDK), perform structured paper analysis and multi-paper comparisons, and evaluate retrieval & generation quality with **RAGAS**, **Gemini-as-Judge**, **DeepEval** (optional), and real experimental comparisons.

## Architecture

```text
PDF Upload
    ↓
PyMuPDF Validation & Metadata Extraction (modules/document_loader.py)
    ↓
Page-Aware Recursive Chunking (modules/text_chunker.py)
    ↓
Sentence Transformer Embeddings (modules/embedding_manager.py)
    ↓
FAISS Vector Index + BM25 Index (vector_store.py / bm25_retriever.py)
    ↓
User Question
    ↓
Dense Retrieval + BM25 Retrieval
    ↓
Reciprocal Rank Fusion — RRF (modules/hybrid_retriever.py)
    ↓
Cross-Encoder Reranking (modules/reranker.py)
    ↓
Google Gemini API Answer + Exact Citations (llm_generator.py / citation_manager.py)
    ↓
RAGAS / DeepEval / Retrieval Benchmark (evaluation/)
    ↓
Interactive Streamlit + Plotly Dashboard (app.py / pages/)
```

## Key Features

- **Multi-PDF Ingestion & Validation**: Rejects empty, corrupted, encrypted, non-PDF, and oversized files; deduplicates via SHA-256; extracts title, authors, page count, subject, keywords, and page-level text.
- **Hybrid RAG Retrieval**:
  - Dense semantic retrieval via `sentence-transformers/all-MiniLM-L6-v2` + FAISS `IndexFlatIP` (cosine similarity).
  - Sparse keyword retrieval via `BM25Okapi` with a scientific-text tokenizer preserving acronyms, metrics, and hyphenated compounds.
  - Reciprocal Rank Fusion (RRF): $\text{score}(d) = \sum \frac{1}{k + \text{rank}(d)}$ with duplicate removal and full provenance (`dense_rank`, `bm25_rank`, `rrf_score`).
- **Cross-Encoder Reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks top candidates and displays initial vs. reranked rank deltas.
- **Strictly Grounded Gemini Answers**: Uses the current `google-genai` Interactions API (`client.interactions.create`) with `gemini-helium` by default, strict anti-hallucination system instructions, inline `[Source N]` citations, and explicit not-found handling.
- **10 Research Paper Analysis Capabilities**: Summarization, research objective extraction, methodology explanation, dataset identification, algorithm/model identification, quantitative results & findings, limitations, future work, multi-paper comparison, and technical Q&A.
- **Automated Evaluation**: Computes Faithfulness, Answer Relevancy, Context Precision, Context Recall, and Answer Correctness via official RAGAS, Gemini-as-Judge, Deterministic IR metrics, and optional DeepEval — **zero fabricated scores**.
- **Interactive Retrieval Comparison**: Benchmarks Vector RAG, BM25, Hybrid RRF, and Hybrid + Reranker on real data and visualizes precision, recall, MRR, relevance, and latency with Plotly.
- **Optional Modular Backend**: Ready for FastAPI wrapping via `modules/pipeline.py` (`RAGPipeline`).

## Project Structure

```text
AI_Research_Paper_Analyzer/
├── app.py                        # Streamlit entry point & sidebar navigation
├── config.py                     # Central env-backed config & logging
├── requirements.txt
├── .env.example
├── data/
│   ├── uploaded_papers/
│   ├── processed/
│   └── evaluation_dataset/
│       └── sample_eval_dataset.json
├── database/
│   └── storage.py                # SQLite persistence layer
├── modules/
│   ├── document_loader.py        # PyMuPDF loader & validator
│   ├── text_chunker.py           # LangChain page-aware chunker
│   ├── embedding_manager.py      # Sentence Transformers embeddings
│   ├── vector_store.py           # Persistent FAISS index
│   ├── bm25_retriever.py         # BM25 keyword retriever
│   ├── hybrid_retriever.py       # RRF fusion orchestrator
│   ├── reranker.py               # Cross-Encoder reranker
│   ├── citation_manager.py       # Provenance & citation formatting
│   ├── llm_generator.py          # Google Gemini Interactions API client
│   ├── paper_analyzer.py         # Structured analysis & comparison
│   └── pipeline.py               # Unified RAGPipeline coordinator
├── evaluation/
│   ├── dataset.py                # Eval dataset schema & I/O
│   ├── metrics.py                # Real IR & lexical/semantic metrics
│   ├── ragas_evaluator.py        # RAGAS / Gemini Judge / Deterministic runner
│   ├── deepeval_evaluator.py     # Optional DeepEval runner
│   └── comparison.py             # 4-way retrieval benchmark runner
├── pages/
│   ├── dashboard.py
│   ├── upload.py
│   ├── document_library.py
│   ├── ask_ai.py
│   ├── paper_analysis.py
│   ├── compare_papers.py
│   ├── evaluation_dashboard.py
│   ├── retrieval_comparison.py
│   └── settings.py
├── ui/
│   └── theme.py                  # CSS theme, KPI cards, Plotly styling
└── tests/
    ├── test_chunking.py
    ├── test_retrieval.py
    └── test_evaluation.py
```

## Quick Start

### 1. Create a virtual environment and install dependencies

```bash
cd AI_Research_Paper_Analyzer
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure your Google Gemini API key

```bash
cp .env.example .env
```

Edit `.env` and add your real key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-helium
```

*(Never commit `.env` to Git. Keys are never logged or exposed in the UI.)*

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

### 4. Run automated tests

```bash
pytest -v
```

## Portfolio / Technical Interview Highlights

- **Why Hybrid RAG?** Dense embeddings excel at paraphrases and conceptual similarity, while BM25 excels at exact technical terms, dataset names, formulas, and acronyms (e.g., `BLEU-4`, `d_k`, `ResNet-50`). Combining them via RRF consistently boosts recall without score-calibration headaches.
- **Why Cross-Encoder Reranking?** Bi-encoders compress query and chunk independently; Cross-Encoders run joint attention across query-chunk pairs for higher precision on the final top-$k$ sent to Gemini.
- **Why Automated Evaluation?** Separating retrieval quality (`Context Precision`, `Context Recall`, `MRR`) from generation quality (`Faithfulness`, `Answer Relevancy`, `Answer Correctness`) makes failure attribution measurable and actionable.
