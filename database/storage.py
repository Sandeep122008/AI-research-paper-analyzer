"""SQLite persistence layer for documents, chunks, Q&A logs, evaluations, and settings."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import DB_PATH, logger


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class AppStorage:
    """Thread-safe lightweight SQLite storage manager."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    authors TEXT,
                    subject TEXT,
                    keywords TEXT,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    char_count INTEGER NOT NULL DEFAULT 0,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    file_path TEXT NOT NULL,
                    file_hash TEXT UNIQUE NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    chunk_overlap INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    word_count INTEGER NOT NULL,
                    metadata_json TEXT,
                    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS qa_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    retrieval_method TEXT NOT NULL,
                    citations_json TEXT,
                    contexts_json TEXT,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    model_name TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluations (
                    run_id TEXT PRIMARY KEY,
                    framework TEXT NOT NULL,
                    retrieval_method TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    num_samples INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS comparisons (
                    comparison_id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS activities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    # ---- Documents ----
    def upsert_document(self, doc: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, title, authors, subject, keywords,
                    page_count, chunk_count, char_count, file_size_bytes,
                    file_path, file_hash, chunk_size, chunk_overlap, uploaded_at
                ) VALUES (
                    :doc_id, :filename, :title, :authors, :subject, :keywords,
                    :page_count, :chunk_count, :char_count, :file_size_bytes,
                    :file_path, :file_hash, :chunk_size, :chunk_overlap, :uploaded_at
                )
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    title = excluded.title,
                    authors = excluded.authors,
                    subject = excluded.subject,
                    keywords = excluded.keywords,
                    page_count = excluded.page_count,
                    chunk_count = excluded.chunk_count,
                    char_count = excluded.char_count,
                    file_size_bytes = excluded.file_size_bytes,
                    file_path = excluded.file_path,
                    chunk_size = excluded.chunk_size,
                    chunk_overlap = excluded.chunk_overlap,
                    uploaded_at = excluded.uploaded_at
                """,
                {
                    **doc,
                    "uploaded_at": doc.get("uploaded_at") or _utc_now(),
                },
            )

    def get_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            return dict(row) if row else None

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY uploaded_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        doc = self.get_document(doc_id)
        if not doc:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        self.log_activity(
            "document_deleted", f"Removed document: {doc['title']} ({doc['filename']})"
        )
        return doc

    # ---- Chunks ----
    def replace_document_chunks(self, doc_id: str, chunks: List[Dict[str, Any]]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, doc_title, filename, page_number,
                    chunk_index, text, char_count, word_count, metadata_json
                ) VALUES (
                    :chunk_id, :doc_id, :doc_title, :filename, :page_number,
                    :chunk_index, :text, :char_count, :word_count, :metadata_json
                )
                """,
                [
                    {
                        "chunk_id": c["chunk_id"],
                        "doc_id": c["doc_id"],
                        "doc_title": c["doc_title"],
                        "filename": c["filename"],
                        "page_number": int(c["page_number"]),
                        "chunk_index": int(c["chunk_index"]),
                        "text": c["text"],
                        "char_count": int(c.get("char_count", len(c["text"]))),
                        "word_count": int(
                            c.get("word_count", len(c["text"].split()))
                        ),
                        "metadata_json": json.dumps(c.get("metadata", {})),
                    }
                    for c in chunks
                ],
            )
            conn.execute(
                "UPDATE documents SET chunk_count = ? WHERE doc_id = ?",
                (len(chunks), doc_id),
            )

    def list_chunks(self, doc_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"SELECT * FROM chunks WHERE doc_id IN ({placeholders}) ORDER BY doc_id, page_number, chunk_index",
                    doc_ids,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks ORDER BY doc_id, page_number, chunk_index"
                ).fetchall()

        result: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            except json.JSONDecodeError:
                item["metadata"] = {}
            result.append(item)
        return result

    # ---- Q&A History ----
    def log_qa(
        self,
        question: str,
        answer: str,
        retrieval_method: str,
        citations: List[Dict[str, Any]],
        contexts: List[Dict[str, Any]],
        latency_ms: float,
        model_name: str,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO qa_history (
                    question, answer, retrieval_method, citations_json,
                    contexts_json, latency_ms, model_name, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    question,
                    answer,
                    retrieval_method,
                    json.dumps(citations),
                    json.dumps(contexts),
                    float(latency_ms),
                    model_name,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_qa_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM qa_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["citations"] = json.loads(d.pop("citations_json") or "[]")
            d["contexts"] = json.loads(d.pop("contexts_json") or "[]")
            out.append(d)
        return out

    def count_questions(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM qa_history").fetchone()
            return int(row["cnt"]) if row else 0

    def clear_qa_history(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM qa_history")

    # ---- Evaluations ----
    def save_evaluation(
        self,
        run_id: str,
        framework: str,
        retrieval_method: str,
        dataset_name: str,
        num_samples: int,
        summary: Dict[str, Any],
        details: List[Dict[str, Any]],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluations (
                    run_id, framework, retrieval_method, dataset_name,
                    num_samples, summary_json, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    framework,
                    retrieval_method,
                    dataset_name,
                    int(num_samples),
                    json.dumps(summary),
                    json.dumps(details),
                    _utc_now(),
                ),
            )
        self.log_activity(
            "evaluation_completed",
            f"{framework} evaluation on '{dataset_name}' ({retrieval_method}, {num_samples} samples)",
        )

    def list_evaluations(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluations ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = json.loads(d.pop("summary_json") or "{}")
            d["details"] = json.loads(d.pop("details_json") or "[]")
            out.append(d)
        return out

    # ---- Comparisons ----
    def save_comparison(
        self,
        comparison_id: str,
        dataset_name: str,
        results: List[Dict[str, Any]],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO comparisons (
                    comparison_id, dataset_name, results_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (comparison_id, dataset_name, json.dumps(results), _utc_now()),
            )
        self.log_activity(
            "comparison_completed",
            f"Retrieval comparison on '{dataset_name}' ({len(results)} methods)",
        )

    def list_comparisons(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM comparisons ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["results"] = json.loads(d.pop("results_json") or "[]")
            out.append(d)
        return out

    # ---- Activities ----
    def log_activity(
        self,
        event_type: str,
        description: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO activities (event_type, description, metadata_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (event_type, description, json.dumps(metadata or {}), _utc_now()),
            )

    def list_activities(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM activities ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            out.append(d)
        return out

    # ---- Settings ----
    def save_settings(self, settings_dict: Dict[str, Any]) -> None:
        now = _utc_now()
        with self._connect() as conn:
            for k, v in settings_dict.items():
                conn.execute(
                    """
                    INSERT INTO settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (k, json.dumps(v), now),
                )

    def load_settings(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
        out: Dict[str, Any] = {}
        for r in rows:
            try:
                out[r["key"]] = json.loads(r["value_json"])
            except json.JSONDecodeError:
                logger.warning("Skipping malformed setting key=%s", r["key"])
        return out

    def get_dashboard_metrics(self) -> Dict[str, Any]:
        docs = self.list_documents()
        total_chunks = sum(int(d.get("chunk_count", 0)) for d in docs)
        total_pages = sum(int(d.get("page_count", 0)) for d in docs)
        evals = self.list_evaluations(limit=25)

        faithfulness_scores = [
            e["summary"]["faithfulness"]
            for e in evals
            if isinstance(e["summary"].get("faithfulness"), (int, float))
        ]
        relevancy_scores = [
            e["summary"]["answer_relevancy"]
            for e in evals
            if isinstance(e["summary"].get("answer_relevancy"), (int, float))
        ]

        return {
            "total_papers": len(docs),
            "total_chunks": total_chunks,
            "total_pages": total_pages,
            "total_questions": self.count_questions(),
            "avg_faithfulness": (
                sum(faithfulness_scores) / len(faithfulness_scores)
                if faithfulness_scores
                else None
            ),
            "avg_relevancy": (
                sum(relevancy_scores) / len(relevancy_scores)
                if relevancy_scores
                else None
            ),
            "total_evaluations": len(evals),
        }
