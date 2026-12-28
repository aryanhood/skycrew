"""Grounded SOP Question Answering with real Gemini + Pinecone + LangSmith tracing."""

from __future__ import annotations

import re
import time
from typing import Protocol

from google import genai
from google.genai import types as genai_types
from langsmith import Client as LangSmithClient
from langsmith import traceable, tracing_context
from pydantic import BaseModel, Field

from skycrew.config import (
    LlmConfig,
    TracingConfig,
    load_llm_config,
    load_optional_tracing_config,
    verify_langsmith_connection,
)
from skycrew.rag.local_store import SopStore, build_sop_store
from skycrew.rag.pinecone_store import RetrievedChunk, _is_retryable_error
from skycrew.telemetry_cost import log_llm_usage

_CITATION_RE = re.compile(r"\bSOP-\d{3}\b")

_SYSTEM_PROMPT = """You are SkyCrew's Drone Operations SOP Assistant.
Answer the operator's question using ONLY the retrieved SOP excerpts below.
Rules:
1. Every factual claim must cite the exact source ID in brackets, e.g. [SOP-014].
2. Include all specific numbers, thresholds, or conditions from the matching SOP.
3. If the retrieved SOP excerpts do NOT contain the answer, reply ONLY with:
   Not found in SOPs.
4. Never invent rules, numbers, or SOP IDs outside the provided excerpts."""


class RagQaError(RuntimeError):
    """Raised when SOP QA fails."""


class RagAnswer(BaseModel):
    """Structured output of a single SOP RAG query."""

    query: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    abstained: bool = False
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None


class TextGenerator(Protocol):
    """Minimal thread-safe generation interface returning `(text, input_tokens, output_tokens)`."""

    def generate(self, prompt: str) -> tuple[str, int | None, int | None]: ...


def extract_citations(text: str) -> list[str]:
    """Return deduplicated SOP-XXX citations preserving order of appearance."""
    seen: list[str] = []
    for match in _CITATION_RE.findall(text):
        if match not in seen:
            seen.append(match)
    return seen


def is_abstention(text: str) -> bool:
    """Return True if the answer explicitly abstains as 'Not found in SOPs'."""
    lower = text.lower()
    return "not found in sop" in lower


class GeminiGenerator:
    """Real Gemini LLM text generator with bounded retry/backoff and thread-safe token returns."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout_s: float = 20.0,
        retry_delays_s: tuple[float, ...] = (2.0, 4.0),
    ) -> None:
        if not api_key or not api_key.strip():
            raise RagQaError("GEMINI_API_KEY is required for GeminiGenerator.")
        self._client = genai.Client(
            api_key=api_key.strip(),
            http_options=genai_types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        self.model = model
        self.retry_delays_s = retry_delays_s

    def generate(self, prompt: str) -> tuple[str, int | None, int | None]:
        last_exc: Exception | None = None
        attempts = len(self.retry_delays_s) + 1
        for idx in range(attempts):
            t0 = time.perf_counter()
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=_SYSTEM_PROMPT,
                        temperature=0.0,
                    ),
                )
                usage = getattr(resp, "usage_metadata", None)
                in_tok = getattr(usage, "prompt_token_count", None) if usage else None
                out_tok = getattr(usage, "candidates_token_count", None) if usage else None
                log_llm_usage(
                    component="rag_qa",
                    model=self.model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return (resp.text or "").strip(), in_tok, out_tok
            except Exception as exc:
                last_exc = exc
                if idx >= len(self.retry_delays_s) or not _is_retryable_error(exc):
                    raise RagQaError(f"Gemini generate_content failed: {exc}") from exc
                wait_s = self.retry_delays_s[idx]
                print(
                    f"[GeminiGenerator] Rate-limit/transient error; retrying in {wait_s:.0f}s ..."
                )
                time.sleep(wait_s)
        raise RagQaError(f"Gemini generate_content failed after retries: {last_exc}")


def _format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(No SOP excerpts retrieved.)"
    lines: list[str] = []
    for ch in chunks:
        lines.append(f"[{ch.source_id}] (score={ch.score:.3f}, title={ch.title})\n{ch.text}")
    return "\n\n---\n\n".join(lines)


class SopRagAssistant:
    """Coordinates SOP retrieval (local SQLite FTS5 or Pinecone), Gemini grounded answering, and LangSmith tracing."""

    def __init__(
        self,
        store: SopStore | None = None,
        generator: TextGenerator | None = None,
        *,
        llm_cfg: LlmConfig | None = None,
        tracing_cfg: TracingConfig | None = None,
        langsmith_client: LangSmithClient | None = None,
        verify_tracing: bool = True,
    ) -> None:
        self.store: SopStore = store or build_sop_store(llm_cfg=llm_cfg)
        if generator is None:
            cfg = llm_cfg or load_llm_config()
            generator = GeminiGenerator(api_key=cfg.gemini_api_key, model=cfg.gemini_model)
        self.generator = generator

        self._ls_project = "skycrew"
        self._ls_client = langsmith_client
        if self._ls_client is None and verify_tracing:
            t_cfg = tracing_cfg or load_optional_tracing_config()
            if t_cfg is not None:
                verify_langsmith_connection(t_cfg)
                self._ls_project = t_cfg.langsmith_project
                self._ls_client = LangSmithClient(
                    api_key=t_cfg.langsmith_api_key,
                    api_url=t_cfg.langsmith_endpoint,
                )

    def _run_pipeline(self, query: str, top_k: int) -> RagAnswer:
        t0 = time.perf_counter()

        @traceable(run_type="retriever", name="search_sops")
        def _retrieve(q: str) -> list[dict]:
            hits = self.store.search_sops(q, top_k=top_k)
            return [h.model_dump() for h in hits]

        @traceable(run_type="llm", name="gemini_sop_answer")
        def _answer(q: str, excerpts: str) -> tuple[str, int | None, int | None]:
            prompt = f"Question: {q}\n\nRetrieved SOP Excerpts:\n{excerpts}"
            res = self.generator.generate(prompt)
            if isinstance(res, tuple):
                return res
            return str(res), None, None

        raw_hits = _retrieve(query)
        chunks = [RetrievedChunk.model_validate(item) for item in raw_hits]
        context = _format_context(chunks)
        answer_text, in_tok, out_tok = _answer(query, context)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RagAnswer(
            query=query,
            answer=answer_text,
            citations=extract_citations(answer_text),
            retrieved_sources=[c.source_id for c in chunks],
            abstained=is_abstention(answer_text),
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    def ask(self, query: str, *, top_k: int = 5) -> RagAnswer:
        """Run grounded SOP QA and emit a real LangSmith trace when client is configured."""
        if self._ls_client is not None:
            with tracing_context(
                client=self._ls_client,
                project_name=self._ls_project,
                enabled=True,
            ):
                traced_fn = traceable(
                    run_type="chain",
                    name="skycrew_rag_qa",
                    project_name=self._ls_project,
                    client=self._ls_client,
                )(self._run_pipeline)
                return traced_fn(query, top_k)
        return self._run_pipeline(query, top_k)
