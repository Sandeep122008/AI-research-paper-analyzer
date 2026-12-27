"""Document Library page for inspecting metadata, chunks, and managing stored papers."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.pipeline import RAGPipeline
from ui.theme import render_hero


def render(pipeline: RAGPipeline) -> None:
    render_hero(
        "Document Library",
        "Browse uploaded research papers, inspect extracted metadata and page-level chunks, rebuild indexes, or remove documents.",
    )

    docs = pipeline.storage.list_documents()
    if not docs:
        st.info("Your library is empty. Upload PDFs from the **Upload Research Papers** page.")
        return

    top_l, top_r = st.columns([3, 1])
    with top_l:
        search = st.text_input(
            "Filter library by title, author, or filename",
            placeholder="e.g., transformer, attention, Vaswani...",
        )
    with top_r:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("Rebuild FAISS + BM25", width='stretch'):
            with st.spinner("Rebuilding vector and BM25 indexes..."):
                try:
                    stats = pipeline.rebuild_indexes()
                    st.success(
                        f"Rebuilt indexes: {stats['faiss_count']} FAISS vectors & {stats['bm25_count']} BM25 chunks."
                    )
                except Exception as exc:
                    st.error(f"Index rebuild failed: {exc}")

    filtered_docs = [
        d
        for d in docs
        if not search.strip()
        or search.lower() in f"{d['title']} {d.get('authors','')} {d['filename']}".lower()
    ]

    st.caption(f"Showing {len(filtered_docs)} of {len(docs)} paper(s)")

    for doc in filtered_docs:
        with st.expander(f"📄 {doc['title']} — {doc['page_count']} pages • {doc['chunk_count']} chunks"):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pages", doc["page_count"])
            m2.metric("Chunks", doc["chunk_count"])
            m3.metric("Characters", f"{doc['char_count']:,}")
            m4.metric("Chunk Config", f"{doc['chunk_size']} / {doc['chunk_overlap']}")

            st.markdown(
                f"**Authors:** {doc.get('authors') or 'Unknown'}  \n"
                f"**Filename:** `{doc['filename']}`  \n"
                f"**Document ID:** `{doc['doc_id']}`  \n"
                f"**Uploaded:** {doc['uploaded_at']}"
            )
            if doc.get("subject"):
                st.markdown(f"**Subject:** {doc['subject']}")
            if doc.get("keywords"):
                st.markdown(f"**Keywords:** {doc['keywords']}")

            chunks = pipeline.storage.list_chunks(doc_ids=[doc["doc_id"]])
            if chunks:
                pages = sorted({c["page_number"] for c in chunks})
                selected_page = st.selectbox(
                    "Preview chunks by page",
                    options=["All"] + pages,
                    key=f"page_filter_{doc['doc_id']}",
                )
                shown = (
                    chunks
                    if selected_page == "All"
                    else [c for c in chunks if c["page_number"] == selected_page]
                )
                chunk_df = pd.DataFrame(
                    [
                        {
                            "Chunk #": c["chunk_index"],
                            "Page": c["page_number"],
                            "Words": c["word_count"],
                            "Excerpt": c["text"][:220] + ("..." if len(c["text"]) > 220 else ""),
                        }
                        for c in shown[:50]
                    ]
                )
                st.dataframe(chunk_df, width='stretch', hide_index=True)

            if st.button(
                "Delete Paper",
                key=f"del_{doc['doc_id']}",
                type="secondary",
            ):
                with st.spinner(f"Removing '{doc['title']}' and updating indexes..."):
                    pipeline.delete_document(doc["doc_id"])
                    st.success(f"Removed '{doc['title']}'.")
                    st.rerun()
