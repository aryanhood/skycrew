"""Unit tests for LocalSopStore (SQLite FTS5 / BM25) and SOP_STORE_BACKEND switching."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from skycrew.agents.planner import PlannerAgent
from skycrew.config import (
    SkyCrewConfigError,
    load_config,
    load_sop_store_config,
)
from skycrew.models import GeoPoint
from skycrew.rag.local_store import LocalSopStore, build_sop_store, default_local_sop_db_path
from skycrew.rag.pinecone_store import NAMESPACE_MEMORY, NAMESPACE_SOPS, RagStoreError
from skycrew.rag.qa import SopRagAssistant


class _OfflineGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.last_prompt = ""

    def generate(self, prompt: str) -> tuple[str, int | None, int | None]:
        self.last_prompt = prompt
        return self.reply, 42, 12


def test_local_sop_store_zero_network_and_65_sop_retrieval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LocalSopStore ingests all 65 SOPs and answers queries with zero network access."""

    def _forbid_network(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("LocalSopStore must not make any network connections")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    store = LocalSopStore(db_path=tmp_path / "sops.db")
    try:
        stats = store.index_stats()
        assert stats["backend"] == "local_fts5"
        assert stats["namespaces"][NAMESPACE_SOPS] == 65
        assert stats["namespaces"][NAMESPACE_MEMORY] == 0

        # Canonical search_sops & ergonomic alias query_sops return identical results
        wind_hits = store.search_sops(
            "What is the maximum sustained wind speed and gust spread?", top_k=3
        )
        assert wind_hits[0].source_id == "SOP-014"
        assert wind_hits[0].namespace == NAMESPACE_SOPS
        assert 0.0 < wind_hits[0].score < 1.0
        assert [h.source_id for h in store.query_sops("maximum sustained wind speed", top_k=3)] == [
            h.source_id for h in store.search_sops("maximum sustained wind speed", top_k=3)
        ]

        alt_hits = store.query_sops("maximum AGL altitude ceiling 120 meters waiver", top_k=3)
        assert alt_hits[0].source_id == "SOP-001"

        lightning_hits = store.query_sops("lightning stand-down radius wait time resume", top_k=3)
        assert lightning_hits[0].source_id == "SOP-017"

        lipo_hits = store.query_sops("smoking LiPo battery thermal runaway CO2 reignition", top_k=3)
        assert lipo_hits[0].source_id == "SOP-033"

        # Punctuation / FTS5 operators / empty queries must never raise OperationalError
        assert store.search_sops("", top_k=5) == []
        assert store.search_sops("??? --- () [] / :", top_k=5) == []
        tricky = store.search_sops('SOP-027: C2 lost-link (5s) OR "NOT" / hover?', top_k=3)
        assert any(h.source_id == "SOP-027" for h in tricky)
    finally:
        store.close()


def test_local_sop_store_defaults_to_persistent_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SKYCREW_LOCAL_SOP_DB", raising=False)
    assert default_local_sop_db_path() == "data/local_sops.db"

    custom_db = tmp_path / "custom_local_sops.db"
    monkeypatch.setenv("SKYCREW_LOCAL_SOP_DB", str(custom_db))
    store = LocalSopStore()
    try:
        assert store.db_path == str(custom_db)
        assert custom_db.exists()
    finally:
        store.close()


def test_local_sop_store_recall_on_frozen_90_answerable_queries(tmp_path: Path) -> None:
    """Verify high Recall@5 on the frozen 90 answerable SOP queries completely offline."""
    payload = json.loads(Path("eval/test_queries_100.json").read_text(encoding="utf-8"))
    answerable = [q for q in payload["queries"] if q["answerable"]]
    assert len(answerable) == 90

    store = LocalSopStore(db_path=tmp_path / "recall.db")
    try:
        hits_at_5 = 0
        for item in answerable:
            retrieved = [c.source_id for c in store.search_sops(item["query"], top_k=5)]
            if any(src in retrieved for src in item["expected_sources"]):
                hits_at_5 += 1
        recall_at_5 = hits_at_5 / len(answerable)
        assert recall_at_5 >= 0.95, (
            f"Expected Recall@5 >= 95%, got {hits_at_5}/{len(answerable)} ({recall_at_5:.1%})"
        )
    finally:
        store.close()


def test_local_sop_store_mission_memory_roundtrip_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "local_sops.db"
    store = LocalSopStore(db_path=db_file)
    try:
        saved_id = store.store_mission_memory(
            "msn-rotterdam-42",
            "Completed refinery tank farm inspection; steam plume drifted east from cooling tower.",
            metadata={"site_id": "rotterdam_refinery"},
        )
        assert saved_id == "msn-rotterdam-42"
        # Upsert replaces previous summary for the same mission_id without duplicates
        store.save_mission_memory(
            "msn-rotterdam-42",
            "Completed refinery flare stack upwind inspection with clear visibility.",
            metadata={"site_id": "rotterdam_refinery"},
        )
        assert store.index_stats()["namespaces"][NAMESPACE_MEMORY] == 1

        recalled = store.recall_mission_memory("refinery flare stack upwind", top_k=3)
        assert len(recalled) == 1
        assert recalled[0].source_id == "msn-rotterdam-42"
        assert recalled[0].namespace == NAMESPACE_MEMORY

        with pytest.raises(RagStoreError):
            store.save_mission_memory("   ", "valid summary")
    finally:
        store.close()

    # Reopen from disk and confirm persisted memory + SOP index remain searchable
    reopened = LocalSopStore(db_path=db_file)
    try:
        assert reopened.index_stats()["namespaces"][NAMESPACE_SOPS] == 65
        assert reopened.index_stats()["namespaces"][NAMESPACE_MEMORY] == 1
        recalled_after = reopened.search_mission_memory("flare stack", top_k=3)
        assert [c.source_id for c in recalled_after] == ["msn-rotterdam-42"]
    finally:
        reopened.close()


def test_local_sop_store_integrates_with_qa_and_planner(tmp_path: Path) -> None:
    store = LocalSopStore(db_path=tmp_path / "qa_plan.db")
    try:
        store.store_mission_memory(
            "msn-prev-1", "Previous north yard sweep completed cleanly at 35m."
        )

        # 1. SopRagAssistant integration
        gen = _OfflineGenerator("Maximum sustained wind is 12 m/s [SOP-014].")
        qa = SopRagAssistant(store=store, generator=gen, verify_tracing=False)
        ans = qa.ask("What is the sustained wind limit?", top_k=3)
        assert "SOP-014" in ans.retrieved_sources
        assert ans.citations == ["SOP-014"]
        assert ans.input_tokens == 42
        assert ans.output_tokens == 12
        assert "SOP-014" in gen.last_prompt

        # 2. PlannerAgent tool-calling integration
        class _TwoTurnLlm:
            def __init__(self) -> None:
                self.turn = 0

            def invoke(self, messages):  # type: ignore[no-untyped-def]
                self.turn += 1
                if self.turn == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "c1",
                                "name": "search_sops",
                                "args": {"query": "maximum AGL altitude ceiling"},
                            },
                            {
                                "id": "c2",
                                "name": "recall_mission_memory",
                                "args": {"query": "north yard sweep"},
                            },
                        ],
                    )
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "c3",
                            "name": "propose_mission_plan",
                            "args": {
                                "waypoints_json": '[{"north_m": 30, "east_m": 0, "alt_m": 35, "speed_mps": 6, "action": "INSPECT"}]',
                                "sop_citations": ["SOP-001"],
                                "rationale": "Verified ceiling via local FTS5 store.",
                            },
                        }
                    ],
                )

        planner = PlannerAgent(store=store, llm_with_tools=_TwoTurnLlm())
        plan, events = planner.plan_mission(
            mission_id="msn-local-plan",
            instruction="Inspect north yard at 35m",
            home=GeoPoint(lat=47.3977, lon=8.5456),
        )
        assert plan.sop_citations == ["SOP-001"]
        search_evt = next(e for e in events if e["tool"] == "search_sops")
        mem_evt = next(e for e in events if e["tool"] == "recall_mission_memory")
        assert "SOP-001" in search_evt["hits"]
        assert "msn-prev-1" in mem_evt["hits"]
    finally:
        store.close()


def test_sop_store_backend_config_and_factory(tmp_path: Path) -> None:
    # Default backend is local (zero Pinecone/Gemini keys required)
    default_cfg = load_sop_store_config(env={}, load_dotenv_file=False)
    assert default_cfg.backend == "local"

    store = build_sop_store(
        env={"SKYCREW_LOCAL_SOP_DB": str(tmp_path / "factory.db")}, load_dotenv_file=False
    )
    try:
        assert isinstance(store, LocalSopStore)
        assert store.index_stats()["namespaces"][NAMESPACE_SOPS] == 65
    finally:
        store.close()

    # Selecting pinecone explicitly fails fast without PINECONE_API_KEY
    with pytest.raises(SkyCrewConfigError, match="PINECONE_API_KEY"):
        build_sop_store(env={"SOP_STORE_BACKEND": "pinecone"}, load_dotenv_file=False)

    # Invalid backend fails fast
    with pytest.raises(SkyCrewConfigError, match="SOP_STORE_BACKEND"):
        load_sop_store_config(env={"SOP_STORE_BACKEND": "redis"}, load_dotenv_file=False)

    # Full load_config with default offline-first local backend does not require PINECONE_API_KEY
    full_cfg = load_config(
        env={
            "GEMINI_API_KEY": "gem-key",
            "MAVSDK_ADDRESS": "udp://:14540",
        },
        load_dotenv_file=False,
    )
    assert full_cfg.sop_store_backend == "local"
    assert full_cfg.pinecone_api_key == ""
