"""Zero-latency local SQLite FTS5 / BM25 SOP & mission memory store (stdlib-only).

Drop-in local backend default (`SOP_STORE_BACKEND=local`) for the 65 static SOP Markdown files
(`knowledge/sops/SOP-*.md`) plus persistent local SQLite mission memory.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from skycrew.config import (
    LlmConfig,
    RagConfig,
    load_rag_config,
    load_sop_store_config,
)
from skycrew.rag.pinecone_store import (
    NAMESPACE_MEMORY,
    NAMESPACE_SOPS,
    PineconeStore,
    RagStoreError,
    RetrievedChunk,
    parse_sop_file,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "must",
        "needed",
        "of",
        "on",
        "or",
        "per",
        "required",
        "should",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "under",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


class SopStore(Protocol):
    """Common interface implemented by both `PineconeStore` and `LocalSopStore`."""

    def search_sops(self, query: str, top_k: int = 5) -> list[RetrievedChunk]: ...

    def save_mission_memory(
        self,
        mission_id: str,
        summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> str: ...

    def search_mission_memory(self, query: str, top_k: int = 5) -> list[RetrievedChunk]: ...


def default_sops_dir() -> Path:
    """Resolve `knowledge/sops` from CWD or relative to the installed package tree."""
    cwd_path = Path("knowledge/sops")
    if cwd_path.is_dir():
        return cwd_path
    pkg_root = Path(__file__).resolve().parents[3] / "knowledge" / "sops"
    if pkg_root.is_dir():
        return pkg_root
    return cwd_path


def _build_fts_query(raw_query: str) -> str:
    """Convert arbitrary natural-language query into a safe FTS5 OR query."""
    raw_tokens = [tok.lower() for tok in _TOKEN_RE.findall(raw_query)]
    if not raw_tokens:
        return ""
    filtered = [tok for tok in raw_tokens if tok not in _STOPWORDS]
    tokens = filtered if filtered else raw_tokens
    # Deduplicate preserving order
    unique = list(dict.fromkeys(tokens))
    return " OR ".join(f'"{tok}"' for tok in unique)


def _bm25_to_score(raw_bm25: float) -> float:
    """Map SQLite FTS5 bm25() (more negative = better) to a monotonic positive score in (0, 1)."""
    mag = abs(float(raw_bm25))
    return round(mag / (1.0 + mag), 4) if mag > 0.0 else 0.0001


def default_local_sop_db_path() -> str:
    """Resolve persistent local SQLite SOP/memory DB path from env or `data/local_sops.db`."""
    env_path = os.environ.get("SKYCREW_LOCAL_SOP_DB", "").strip()
    return env_path if env_path else "data/local_sops.db"


class LocalSopStore:
    """Stdlib-only SQLite FTS5 / BM25 store for SkyCrew SOPs and mission memory.

    Implements both canonical `PineconeStore` method names (`search_sops`,
    `save_mission_memory`, `search_mission_memory`) and ergonomic aliases
    (`query_sops`, `store_mission_memory`, `recall_mission_memory`).
    """

    def __init__(
        self,
        sops_dir: Path | str | None = None,
        *,
        db_path: Path | str | None = None,
        auto_ingest: bool = True,
    ) -> None:
        self.sops_dir = Path(sops_dir) if sops_dir is not None else default_sops_dir()
        self.db_path = str(db_path) if db_path is not None else default_local_sop_db_path()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        if auto_ingest:
            with self._lock:
                existing = self._conn.execute("SELECT COUNT(*) FROM sops_fts").fetchone()[0]
            if existing == 0 and self.sops_dir.is_dir():
                self.ingest_sops(self.sops_dir)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=5000;")
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS sops_fts USING fts5(
                    source_id,
                    title,
                    category,
                    text,
                    tokenize = 'porter unicode61'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    mission_id,
                    title,
                    category,
                    text,
                    metadata_json UNINDEXED,
                    tokenize = 'porter unicode61'
                );
                """
            )
            self._conn.commit()

    def ingest_sops(self, sops_dir: Path | str | None = None) -> int:
        """Parse and index all `SOP-*.md` files into the local FTS5 table."""
        target_dir = Path(sops_dir) if sops_dir is not None else self.sops_dir
        files = sorted(target_dir.glob("SOP-*.md"))
        if not files:
            raise RagStoreError(f"No SOP-*.md files found in {target_dir}")

        docs = [parse_sop_file(p) for p in files]
        rows = [
            (
                doc.source_id,
                doc.title,
                doc.category,
                f"{doc.source_id} | {doc.title} | {doc.category}\n{doc.body}",
            )
            for doc in docs
        ]
        with self._lock:
            self._conn.execute("DELETE FROM sops_fts")
            self._conn.executemany(
                "INSERT INTO sops_fts (source_id, title, category, text) VALUES (?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()
        return len(rows)

    def search_sops(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve top-k SOP documents ranked by SQLite FTS5 BM25."""
        if top_k <= 0:
            return []
        fts_query = _build_fts_query(query)
        if not fts_query:
            return []

        sql = """
            SELECT
                source_id,
                title,
                category,
                text,
                bm25(sops_fts, 4.0, 3.0, 1.5, 1.0) AS rank
            FROM sops_fts
            WHERE sops_fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?
        """
        with self._lock:
            rows = self._conn.execute(sql, (fts_query, top_k)).fetchall()

        return [
            RetrievedChunk(
                record_id=str(row["source_id"]),
                source_id=str(row["source_id"]),
                title=str(row["title"]),
                category=str(row["category"]),
                score=_bm25_to_score(row["rank"]),
                text=str(row["text"]),
                namespace=NAMESPACE_SOPS,
            )
            for row in rows
        ]

    def query_sops(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Alias for `search_sops`."""
        return self.search_sops(query, top_k=top_k)

    def save_mission_memory(
        self,
        mission_id: str,
        summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Persist a verified mission memory summary into local SQLite FTS5."""
        clean_id = mission_id.strip()
        clean_summary = summary.strip()
        if not clean_id or not clean_summary:
            raise RagStoreError("mission_id and summary must be non-empty.")

        meta_json = json.dumps(metadata or {}, sort_keys=True)
        with self._lock:
            self._conn.execute("DELETE FROM memory_fts WHERE mission_id = ?", (clean_id,))
            self._conn.execute(
                """
                INSERT INTO memory_fts (mission_id, title, category, text, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    clean_id,
                    f"Mission Memory {clean_id}",
                    "mission_memory",
                    clean_summary,
                    meta_json,
                ),
            )
            self._conn.commit()
        return clean_id

    def store_mission_memory(
        self,
        mission_id: str,
        summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Alias for `save_mission_memory`."""
        return self.save_mission_memory(mission_id, summary, metadata=metadata)

    def search_mission_memory(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve relevant past mission memories ranked by BM25."""
        if top_k <= 0:
            return []
        fts_query = _build_fts_query(query)
        if not fts_query:
            return []

        sql = """
            SELECT
                mission_id,
                title,
                category,
                text,
                bm25(memory_fts, 3.0, 2.0, 1.0, 1.0) AS rank
            FROM memory_fts
            WHERE memory_fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?
        """
        with self._lock:
            rows = self._conn.execute(sql, (fts_query, top_k)).fetchall()

        return [
            RetrievedChunk(
                record_id=str(row["mission_id"]),
                source_id=str(row["mission_id"]),
                title=str(row["title"]),
                category=str(row["category"]),
                score=_bm25_to_score(row["rank"]),
                text=str(row["text"]),
                namespace=NAMESPACE_MEMORY,
            )
            for row in rows
        ]

    def recall_mission_memory(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Alias for `search_mission_memory`."""
        return self.search_mission_memory(query, top_k=top_k)

    def index_stats(self) -> dict[str, Any]:
        """Return document counts per namespace matching `PineconeStore.index_stats()`."""
        with self._lock:
            sop_count = int(self._conn.execute("SELECT COUNT(*) FROM sops_fts").fetchone()[0])
            mem_count = int(self._conn.execute("SELECT COUNT(*) FROM memory_fts").fetchone()[0])
        return {
            "backend": "local_fts5",
            "db_path": self.db_path,
            "sops_dir": str(self.sops_dir),
            "total_vector_count": sop_count + mem_count,
            "namespaces": {
                NAMESPACE_SOPS: sop_count,
                NAMESPACE_MEMORY: mem_count,
            },
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def build_sop_store(
    *,
    llm_cfg: LlmConfig | None = None,
    rag_cfg: RagConfig | None = None,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = True,
) -> LocalSopStore | PineconeStore:
    """Instantiate the configured SOP store (`SOP_STORE_BACKEND=local|pinecone`)."""
    store_cfg = load_sop_store_config(env=env, load_dotenv_file=load_dotenv_file)
    if store_cfg.backend == "local":
        return LocalSopStore(
            sops_dir=store_cfg.sops_dir,
            db_path=store_cfg.local_db_path,
        )
    resolved_rag = rag_cfg or load_rag_config(env=env, load_dotenv_file=load_dotenv_file)
    return PineconeStore(rag_cfg=resolved_rag, llm_cfg=llm_cfg)
