"""Real Pinecone Serverless RAG store + Gemini embeddings (no local fallback).

Index: `skycrew-sops` (AWS `us-east-1`, dimension=768, metric=`cosine`)
Namespaces:
  - `sops_airspace`: synthetic SOP & airspace regulations
  - `mission_memory`: persistent verified post-flight mission summaries
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol

from google import genai
from google.genai import types as genai_types
from pinecone import Pinecone, ServerlessSpec
from pydantic import BaseModel

from skycrew.config import LlmConfig, RagConfig, load_llm_config, load_rag_config

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
NAMESPACE_SOPS = "sops_airspace"
NAMESPACE_MEMORY = "mission_memory"


class RagStoreError(RuntimeError):
    """Raised when Pinecone or embedding operations fail."""


class SopDocument(BaseModel):
    """Parsed SOP markdown document with frontmatter metadata."""

    source_id: str
    title: str
    category: str
    synthetic: bool = True
    body: str


class RetrievedChunk(BaseModel):
    """Single vector search match returned from Pinecone."""

    record_id: str
    source_id: str
    title: str
    category: str
    score: float
    text: str
    namespace: str


class Embedder(Protocol):
    """Minimal embedding interface for real GeminiEmbedder and test doubles."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def parse_sop_file(path: Path) -> SopDocument:
    """Parse YAML frontmatter and body from a synthetic SOP markdown file."""
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---\n"):
        raise RagStoreError(f"SOP file missing YAML frontmatter: {path}")
    end_idx = raw.find("\n---\n", 4)
    if end_idx == -1:
        raise RagStoreError(f"SOP file has unterminated YAML frontmatter: {path}")

    header_block = raw[4:end_idx]
    body = raw[end_idx + 5 :].strip()
    meta: dict[str, str] = {}
    for line in header_block.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        meta[key.strip()] = val.strip()

    for req in ("source_id", "title", "category"):
        if not meta.get(req):
            raise RagStoreError(f"SOP file {path} missing required header '{req}'")

    synthetic = meta.get("synthetic", "true").lower() == "true"
    return SopDocument(
        source_id=meta["source_id"],
        title=meta["title"],
        category=meta["category"],
        synthetic=synthetic,
        body=body,
    )


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "RATE", "503", "UNAVAILABLE", "TIMEOUT")
    )


class GeminiEmbedder:
    """Real Gemini embedding client using gemini-embedding-001 at 768 dimensions."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = EMBEDDING_MODEL,
        output_dim: int = EMBEDDING_DIM,
        retry_delays_s: tuple[float, ...] = (15.0, 30.0, 60.0),
    ) -> None:
        if not api_key or not api_key.strip():
            raise RagStoreError("GEMINI_API_KEY is required for GeminiEmbedder.")
        self._client = genai.Client(api_key=api_key.strip())
        self.model = model
        self.output_dim = output_dim
        self.retry_delays_s = retry_delays_s

    def _call_with_retry(self, contents: str | list[str]) -> list[list[float]]:
        last_exc: Exception | None = None
        attempts = len(self.retry_delays_s) + 1
        for idx in range(attempts):
            try:
                resp = self._client.models.embed_content(
                    model=self.model,
                    contents=contents,
                    config=genai_types.EmbedContentConfig(output_dimensionality=self.output_dim),
                )
                return [list(emb.values) for emb in resp.embeddings]
            except Exception as exc:
                last_exc = exc
                if idx >= len(self.retry_delays_s) or not _is_retryable_error(exc):
                    raise RagStoreError(f"Gemini embed_content failed: {exc}") from exc
                wait_s = self.retry_delays_s[idx]
                print(f"[GeminiEmbedder] Rate-limit/transient error; retrying in {wait_s:.0f}s ...")
                time.sleep(wait_s)
        raise RagStoreError(f"Gemini embed_content failed after retries: {last_exc}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._call_with_retry(texts)

    def embed_query(self, text: str) -> list[float]:
        vectors = self._call_with_retry(text)
        if not vectors:
            raise RagStoreError("Gemini embed_content returned empty embedding list.")
        return vectors[0]


class PineconeStore:
    """Manages Pinecone Serverless index `skycrew-sops` and both RAG namespaces."""

    def __init__(
        self,
        rag_cfg: RagConfig | None = None,
        llm_cfg: LlmConfig | None = None,
        *,
        pinecone_client: Any | None = None,
        index_client: Any | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        if rag_cfg is None and pinecone_client is None and index_client is None:
            rag_cfg = load_rag_config()
        if llm_cfg is None and embedder is None:
            llm_cfg = load_llm_config()

        self.index_name = rag_cfg.pinecone_index if rag_cfg else "skycrew-sops"
        self._pc = (
            pinecone_client
            if (pinecone_client is not None or index_client is not None)
            else Pinecone(api_key=rag_cfg.pinecone_api_key)  # type: ignore[union-attr]
        )
        self._index = index_client
        self.embedder: Embedder = embedder or GeminiEmbedder(api_key=llm_cfg.gemini_api_key)  # type: ignore[union-attr]

    def ensure_index(self) -> Any:
        """Verify or create Serverless index on AWS us-east-1 with exact 768 dimensions."""
        if self._index is not None:
            return self._index

        existing = {info.name: info for info in self._pc.list_indexes()}
        if self.index_name not in existing:
            self._pc.create_index(
                name=self.index_name,
                dimension=EMBEDDING_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
            )
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                desc = self._pc.describe_index(self.index_name)
                if getattr(desc.status, "ready", False):
                    break
                time.sleep(2.0)
            else:
                raise RagStoreError(
                    f"Pinecone index '{self.index_name}' did not become ready within 120s."
                )
        else:
            desc = self._pc.describe_index(self.index_name)
            if desc.dimension != EMBEDDING_DIM:
                raise RagStoreError(
                    f"Pinecone index '{self.index_name}' has dimension={desc.dimension}, "
                    f"expected {EMBEDDING_DIM} for {EMBEDDING_MODEL}."
                )

        self._index = self._pc.Index(self.index_name)
        return self._index

    def _get_index(self) -> Any:
        if self._index is None:
            self._index = self._pc.Index(self.index_name)
        return self._index

    def ingest_sops(
        self,
        sops_dir: Path = Path("knowledge/sops"),
        *,
        batch_size: int = 10,
        pause_s: float = 1.5,
    ) -> int:
        """Embed and upsert all SOP markdown files into namespace `sops_airspace`."""
        index = self.ensure_index()
        files = sorted(sops_dir.glob("SOP-*.md"))
        if not files:
            raise RagStoreError(f"No SOP-*.md files found in {sops_dir}")

        docs = [parse_sop_file(p) for p in files]
        total = 0
        for start in range(0, len(docs), batch_size):
            batch = docs[start : start + batch_size]
            texts = [f"{doc.source_id} | {doc.title} | {doc.category}\n{doc.body}" for doc in batch]
            vectors = self.embedder.embed_documents(texts)
            records = []
            for doc, vec, text in zip(batch, vectors, texts, strict=True):
                if len(vec) != EMBEDDING_DIM:
                    raise RagStoreError(
                        f"Embedding dimension mismatch for {doc.source_id}: "
                        f"got {len(vec)}, expected {EMBEDDING_DIM}"
                    )
                records.append(
                    {
                        "id": doc.source_id,
                        "values": vec,
                        "metadata": {
                            "source_id": doc.source_id,
                            "title": doc.title,
                            "category": doc.category,
                            "synthetic": doc.synthetic,
                            "text": text,
                        },
                    }
                )
            index.upsert(vectors=records, namespace=NAMESPACE_SOPS)
            total += len(records)
            if start + batch_size < len(docs) and pause_s > 0:
                time.sleep(pause_s)
        return total

    def _search_namespace(
        self,
        query: str,
        *,
        namespace: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        index = self._get_index()
        q_vec = self.embedder.embed_query(query)
        resp = index.query(
            top_k=top_k,
            vector=q_vec,
            namespace=namespace,
            include_metadata=True,
        )
        chunks: list[RetrievedChunk] = []
        for match in getattr(resp, "matches", []) or []:
            meta = getattr(match, "metadata", {}) or {}
            chunks.append(
                RetrievedChunk(
                    record_id=str(getattr(match, "id", "")),
                    source_id=str(meta.get("source_id", getattr(match, "id", ""))),
                    title=str(meta.get("title", "")),
                    category=str(meta.get("category", "")),
                    score=float(getattr(match, "score", 0.0)),
                    text=str(meta.get("text", "")),
                    namespace=namespace,
                )
            )
        return chunks

    def search_sops(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve top-k SOP & airspace documents from `sops_airspace`."""
        return self._search_namespace(query, namespace=NAMESPACE_SOPS, top_k=top_k)

    def save_mission_memory(
        self,
        mission_id: str,
        summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Persist verified mission memory in Pinecone namespace `mission_memory`."""
        if not mission_id.strip() or not summary.strip():
            raise RagStoreError("mission_id and summary must be non-empty.")
        index = self.ensure_index()
        vec = self.embedder.embed_query(summary)
        record_meta = {
            "source_id": mission_id,
            "title": f"Mission Memory {mission_id}",
            "category": "mission_memory",
            "text": summary,
            **(metadata or {}),
        }
        index.upsert(
            vectors=[{"id": mission_id, "values": vec, "metadata": record_meta}],
            namespace=NAMESPACE_MEMORY,
        )
        return mission_id

    def search_mission_memory(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve relevant past mission memories from `mission_memory`."""
        return self._search_namespace(query, namespace=NAMESPACE_MEMORY, top_k=top_k)

    def index_stats(self) -> dict[str, Any]:
        """Return Pinecone index vector counts per namespace."""
        index = self._get_index()
        stats = index.describe_index_stats()
        ns_map = {}
        for ns_name, ns_info in (getattr(stats, "namespaces", {}) or {}).items():
            ns_map[ns_name] = int(getattr(ns_info, "vector_count", 0))
        return {
            "index_name": self.index_name,
            "dimension": int(getattr(stats, "dimension", EMBEDDING_DIM) or EMBEDDING_DIM),
            "total_vector_count": int(getattr(stats, "total_vector_count", 0) or 0),
            "namespaces": ns_map,
        }
