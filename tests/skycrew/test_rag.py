"""Unit tests for SkyCrew Phase 3 SOP corpus, frozen 100-query eval, and RAG scoring."""

from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path
from types import SimpleNamespace

from eval.rag_eval import compute_summary, score_query_result

from skycrew.rag.pinecone_store import (
    EMBEDDING_DIM,
    NAMESPACE_MEMORY,
    NAMESPACE_SOPS,
    PineconeStore,
    parse_sop_file,
)
from skycrew.rag.qa import (
    GeminiGenerator,
    RagAnswer,
    SopRagAssistant,
    extract_citations,
    is_abstention,
)


class _FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.01] * EMBEDDING_DIM for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.01] * EMBEDDING_DIM


class _FakeIndex:
    def __init__(self) -> None:
        self.records: dict[str, list[dict]] = {NAMESPACE_SOPS: [], NAMESPACE_MEMORY: []}

    def upsert(self, *, vectors: list[dict], namespace: str = "") -> None:
        self.records.setdefault(namespace, []).extend(vectors)

    def query(
        self, *, top_k: int, vector: list[float], namespace: str = "", include_metadata: bool = True
    ):
        items = self.records.get(namespace, [])[:top_k]
        matches = [SimpleNamespace(id=r["id"], score=0.91, metadata=r["metadata"]) for r in items]
        return SimpleNamespace(matches=matches)

    def describe_index_stats(self):
        return SimpleNamespace(
            dimension=EMBEDDING_DIM,
            total_vector_count=sum(len(v) for v in self.records.values()),
            namespaces={ns: SimpleNamespace(vector_count=len(v)) for ns, v in self.records.items()},
        )


class _FakeGenerator:
    def __init__(self, reply: str, in_tok: int = 50, out_tok: int = 15) -> None:
        self.reply = reply
        self.in_tok = in_tok
        self.out_tok = out_tok
        self.last_prompt = ""

    def generate(self, prompt: str) -> tuple[str, int | None, int | None]:
        self.last_prompt = prompt
        return self.reply, self.in_tok, self.out_tok


def test_all_65_synthetic_sops_parse_with_unique_ids() -> None:
    files = sorted(Path("knowledge/sops").glob("SOP-*.md"))
    assert len(files) == 65
    docs = [parse_sop_file(p) for p in files]
    ids = [d.source_id for d in docs]
    assert len(set(ids)) == 65
    assert ids[0] == "SOP-001"
    assert ids[-1] == "SOP-065"
    assert all(d.synthetic is True for d in docs)
    assert all(len(d.body) > 40 for d in docs)


def test_frozen_100_queries_schema_and_split() -> None:
    payload = json.loads(Path("eval/test_queries_100.json").read_text(encoding="utf-8"))
    queries = payload["queries"]
    assert payload["synthetic"] is True
    assert len(queries) == 100

    valid_ids = {p.stem for p in Path("knowledge/sops").glob("SOP-*.md")}
    ans = [q for q in queries if q["answerable"]]
    unans = [q for q in queries if not q["answerable"]]
    assert len(ans) == 90
    assert len(unans) == 10

    for q in ans:
        assert len(q["expected_sources"]) >= 1
        assert all(s in valid_ids for s in q["expected_sources"])
        assert len(q["expected_facts"]) >= 1
    for q in unans:
        assert q["expected_sources"] == []
        assert q["expected_facts"] == []


def test_pinecone_store_namespaces_and_dimension_guard(tmp_path: Path) -> None:
    fake_index = _FakeIndex()
    store = PineconeStore(index_client=fake_index, embedder=_FakeEmbedder())

    sop_dir = tmp_path / "sops"
    sop_dir.mkdir()
    (sop_dir / "SOP-001.md").write_text(
        "---\nsource_id: SOP-001\ntitle: Max Alt\ncategory: airspace\nsynthetic: true\n---\nCap is 120 meters.\n",
        encoding="utf-8",
    )
    count = store.ingest_sops(sop_dir, batch_size=5, pause_s=0.0)
    assert count == 1

    store.save_mission_memory("msn-1", "Observed steam vent at north yard")
    sop_hits = store.search_sops("altitude limit", top_k=3)
    mem_hits = store.search_mission_memory("steam vent", top_k=3)
    assert [h.source_id for h in sop_hits] == ["SOP-001"]
    assert [h.source_id for h in mem_hits] == ["msn-1"]
    assert store.index_stats()["namespaces"][NAMESPACE_SOPS] == 1
    assert store.index_stats()["namespaces"][NAMESPACE_MEMORY] == 1


def test_groundedness_rejects_fabricated_citations_and_handles_abstention() -> None:
    assert extract_citations("Per [SOP-014] and [SOP-001], max wind is 12 m/s [SOP-014].") == [
        "SOP-014",
        "SOP-001",
    ]
    assert is_abstention("Not found in SOPs.") is True

    item = {
        "id": "Q-016",
        "query": "Max wind?",
        "answerable": True,
        "expected_sources": ["SOP-014"],
        "expected_facts": ["12 m/s"],
    }
    good = score_query_result(
        item,
        RagAnswer(
            query="Max wind?",
            answer="Maximum sustained wind is 12 m/s [SOP-014].",
            citations=["SOP-014"],
            retrieved_sources=["SOP-014", "SOP-001"],
            abstained=False,
        ),
    )
    assert good["accurate"] is True
    assert good["grounded"] is True

    fabricated = score_query_result(
        item,
        RagAnswer(
            query="Max wind?",
            answer="Maximum sustained wind is 12 m/s [SOP-014] [SOP-999].",
            citations=["SOP-014", "SOP-999"],
            retrieved_sources=["SOP-014"],
            abstained=False,
        ),
    )
    assert fabricated["accurate"] is True
    assert fabricated["grounded"] is False
    assert fabricated["fabricated_citations"] == ["SOP-999"]

    unans_item = {
        "id": "Q-091",
        "query": "Pesticide PSI?",
        "answerable": False,
        "expected_sources": [],
        "expected_facts": [],
    }
    abstained = score_query_result(
        unans_item,
        RagAnswer(
            query="Pesticide PSI?",
            answer="Not found in SOPs.",
            citations=[],
            retrieved_sources=["SOP-043"],
            abstained=True,
        ),
    )
    assert abstained["accurate"] is True
    assert abstained["grounded"] is True

    summary = compute_summary([good, fabricated, abstained])
    assert summary["total_queries"] == 3
    assert summary["fabricated_citation_queries"] == 1


def test_groundedness_is_independent_of_accuracy() -> None:
    item = {
        "id": "Q-004",
        "query": "Max transit speed?",
        "answerable": True,
        "expected_sources": ["SOP-003"],
        "expected_facts": ["10 m/s", "8 km"],
    }
    # Case 1: Fact-incomplete (accurate=False) yet cites retrieved expected SOP-003 -> grounded=True
    partial_but_grounded = score_query_result(
        item,
        RagAnswer(
            query="Max transit speed?",
            answer="Max transit speed is 10 m/s [SOP-003].",
            citations=["SOP-003"],
            retrieved_sources=["SOP-003", "SOP-002"],
            abstained=False,
        ),
    )
    assert partial_but_grounded["accurate"] is False
    assert partial_but_grounded["grounded"] is True

    # Case 2: All facts present (accurate=True) yet omits citation -> grounded=False
    accurate_but_uncited = score_query_result(
        item,
        RagAnswer(
            query="Max transit speed?",
            answer="Within 8 km of Class C/D airports, max transit speed is 10 m/s.",
            citations=[],
            retrieved_sources=["SOP-003"],
            abstained=False,
        ),
    )
    assert accurate_but_uncited["accurate"] is True
    assert accurate_but_uncited["grounded"] is False


def test_rag_assistant_passes_retrieved_context_to_generator(tmp_path: Path) -> None:
    fake_index = _FakeIndex()
    store = PineconeStore(index_client=fake_index, embedder=_FakeEmbedder())
    sop_dir = tmp_path / "sops"
    sop_dir.mkdir()
    (sop_dir / "SOP-014.md").write_text(
        "---\nsource_id: SOP-014\ntitle: Wind\ncategory: weather\nsynthetic: true\n---\nMax wind 12 m/s.\n",
        encoding="utf-8",
    )
    store.ingest_sops(sop_dir, pause_s=0.0)

    gen = _FakeGenerator("Max wind is 12 m/s [SOP-014].", in_tok=64, out_tok=18)
    assistant = SopRagAssistant(store=store, generator=gen, verify_tracing=False)
    ans = assistant.ask("What is max wind?")
    assert "SOP-014" in gen.last_prompt
    assert ans.citations == ["SOP-014"]
    assert ans.abstained is False
    assert ans.latency_ms >= 0.0
    assert ans.input_tokens == 64
    assert ans.output_tokens == 18


def test_rag_assistant_thread_safe_token_counts_and_capped_backoff(tmp_path: Path) -> None:
    """Concurrent ask() calls receive their own exact token counts with zero shared mutable state."""
    fake_index = _FakeIndex()
    store = PineconeStore(index_client=fake_index, embedder=_FakeEmbedder())
    sop_dir = tmp_path / "sops"
    sop_dir.mkdir()
    (sop_dir / "SOP-014.md").write_text(
        "---\nsource_id: SOP-014\ntitle: Wind\ncategory: weather\nsynthetic: true\n---\nMax wind 12 m/s.\n",
        encoding="utf-8",
    )
    store.ingest_sops(sop_dir, pause_s=0.0)

    class _ConcurrentGenerator:
        def generate(self, prompt: str) -> tuple[str, int | None, int | None]:
            # Extract unique token marker from the question
            marker = int(prompt.split("MARKER=")[1].split()[0])
            time.sleep(0.01)
            return f"Answer {marker} [SOP-014].", marker * 10, marker

    assistant = SopRagAssistant(store=store, generator=_ConcurrentGenerator(), verify_tracing=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            i: pool.submit(assistant.ask, f"What is wind MARKER={i} ?") for i in range(1, 13)
        }
        for i, fut in futures.items():
            ans = fut.result()
            assert ans.input_tokens == i * 10
            assert ans.output_tokens == i

    # GeminiGenerator has no mutable last_usage and caps API-facing retry backoff
    gen = GeminiGenerator(api_key="dummy-key", model="gemini-2.5-flash")
    assert not hasattr(gen, "last_usage")
    assert sum(gen.retry_delays_s) <= 10.0
