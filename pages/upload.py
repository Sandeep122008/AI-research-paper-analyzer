"""Upload Research Papers page with multi-PDF validation, chunking config, and ingestion."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.document_loader import PDFValidationError
from modules.pipeline import RAGPipeline
from ui.theme import render_hero


def render(pipeline: RAGPipeline) -> None:
    render_hero(
        "Upload Research Papers",
        "Upload multiple PDF papers to validate, extract page-aware metadata, chunk, embed into FAISS, and index in BM25.",
    )

    col_cfg1, col_cfg2, col_cfg3 = st.columns([1, 1, 1])
    with col_cfg1:
        chunk_size = st.number_input(
            "Chunk Size (characters)",
            min_value=200,
            max_value=4000,
            value=int(pipeline.settings.chunk_size),
            step=50,
            help="Larger chunks preserve broader paragraph context; smaller chunks improve pinpoint retrieval.",
        )
    with col_cfg2:
        chunk_overlap = st.number_input(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=int(chunk_size) - 50,
            value=min(int(pipeline.settings.chunk_overlap), int(chunk_size) - 50),
            step=25,
            help="Overlap prevents splitting key sentences or formulas across chunk boundaries.",
        )
    with col_cfg3:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        force_reprocess = st.checkbox(
            "Force reprocess duplicates",
            value=False,
            help="Re-chunk and re-index a PDF even if the exact file already exists.",
        )

    uploaded_files = st.file_uploader(
        "Select one or more PDF research papers",
        type=["pdf"],
        accept_multiple_files=True,
        help="Corrupted, empty, password-protected, or non-PDF files are safely rejected.",
    )

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) staged for ingestion**")
        if st.button("Process & Index Selected Papers", type="primary", width='stretch'):
            progress = st.progress(0.0, text="Starting PDF ingestion...")
            results_summary = []

            for idx, uploaded in enumerate(uploaded_files):
                progress.progress(
                    idx / len(uploaded_files),
                    text=f"Processing {uploaded.name} ({idx + 1}/{len(uploaded_files)})...",
                )
                try:
                    raw_bytes = uploaded.getvalue()
                    outcome = pipeline.ingest_pdf(
                        filename=uploaded.name,
                        data=raw_bytes,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                        force_reprocess=force_reprocess,
                    )
                    doc = outcome["document"]
                    status_label = (
                        "Duplicate (Skipped)"
                        if outcome["status"] == "duplicate"
                        else "Indexed"
                    )
                    if outcome.get("index_warning"):
                        status_label = "Indexed (BM25 only)"
                        st.warning(
                            f"Vector embedding warning for **{uploaded.name}**: {outcome['index_warning']}"
                        )
                    results_summary.append(
                        {
                            "Filename": uploaded.name,
                            "Title": doc.get("title"),
                            "Authors": doc.get("authors") or "Unknown",
                            "Pages": doc.get("page_count"),
                            "Chunks": outcome.get("chunks_created"),
                            "Status": status_label,
                        }
                    )
                except PDFValidationError as exc:
                    st.error(f"Validation error for **{uploaded.name}**: {exc}")
                    results_summary.append(
                        {
                            "Filename": uploaded.name,
                            "Title": "—",
                            "Authors": "—",
                            "Pages": 0,
                            "Chunks": 0,
                            "Status": f"Rejected: {str(exc)[:60]}",
                        }
                    )
                except Exception as exc:
                    st.error(f"Unexpected error processing **{uploaded.name}**: {exc}")
                    results_summary.append(
                        {
                            "Filename": uploaded.name,
                            "Title": "—",
                            "Authors": "—",
                            "Pages": 0,
                            "Chunks": 0,
                            "Status": f"Failed: {str(exc)[:60]}",
                        }
                    )

            progress.progress(1.0, text="Processing complete.")
            if results_summary:
                st.dataframe(pd.DataFrame(results_summary), width='stretch', hide_index=True)

            # Persist updated chunk defaults quietly
            pipeline.update_settings(
                {"chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap)}
            )

    st.divider()
    docs = pipeline.storage.list_documents()
    st.markdown(f"##### Currently Indexed Papers ({len(docs)})")
    if docs:
        df = pd.DataFrame(
            [
                {
                    "Title": d["title"],
                    "Authors": d["authors"] or "Unknown",
                    "Pages": d["page_count"],
                    "Chunks": d["chunk_count"],
                    "Size (KB)": round(d["file_size_bytes"] / 1024, 1),
                    "Uploaded": d["uploaded_at"],
                }
                for d in docs
            ]
        )
        st.dataframe(df, width='stretch', hide_index=True)
    else:
        st.info("No papers uploaded yet. Drop PDF files above to begin building your research index.")
