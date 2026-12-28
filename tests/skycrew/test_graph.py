"""Unit tests for the 4-agent LangGraph StateGraph (Planner -> Safety -> HITL -> Executor -> Perception)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command
from PIL import Image

from skycrew.agents.perception import PerceptionAgent
from skycrew.agents.planner import PlannerAgent, PlannerError
from skycrew.graph import build_mission_graph
from skycrew.models import AirspaceConfig, GeofencePolygon, GeoPoint, TelemetryState, Waypoint


class _FakeRagStore:
    def __init__(self) -> None:
        self.memories: list[tuple[str, str]] = []

    def search_sops(self, query: str, top_k: int = 4):
        return [
            SimpleNamespace(
                source_id="SOP-001",
                title="Max AGL Ceiling",
                text="Standard cap is 120m; 80m-120m triggers HIGH_RISK.",
            )
        ]

    def search_mission_memory(self, query: str, top_k: int = 3):
        return []

    def save_mission_memory(self, mission_id: str, summary: str, metadata=None) -> str:
        self.memories.append((mission_id, summary))
        return mission_id


class _FakeToolCallingLlm:
    def __init__(self, alt_m: float, north_m: float = 35.0) -> None:
        self.alt_m = alt_m
        self.north_m = north_m
        self.turn = 0

    def invoke(self, messages):
        self.turn += 1
        if self.turn == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "search_sops", "args": {"query": "altitude ceiling"}},
                    {"id": "c2", "name": "recall_mission_memory", "args": {"query": "north yard"}},
                ],
            )
        if self.turn == 2:
            wps = f'[{{"north_m": {self.north_m}, "east_m": 0, "alt_m": {self.alt_m}, "speed_mps": 6, "action": "INSPECT"}}]'
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c3",
                        "name": "propose_mission_plan",
                        "args": {
                            "waypoints_json": wps,
                            "sop_citations": ["SOP-001"],
                            "rationale": "Checked SOP-001.",
                        },
                    }
                ],
            )
        return AIMessage(content="Done.")


class _FakeGraphFlightClient:
    def __init__(self) -> None:
        self.address = "udpout://test:14580"
        self.armed_called = False
        self._poll = 0
        self._armed = False
        self._landed = "ON_GROUND"

    def connect(self, timeout_s: float = 30.0) -> None:
        return None

    def get_home(self) -> GeoPoint:
        return GeoPoint(lat=47.3977, lon=8.5456)

    def read_telemetry(self) -> TelemetryState:
        self._poll += 1
        if self._poll >= 4:
            self._armed = False
            self._landed = "ON_GROUND"
        return TelemetryState(
            position=GeoPoint(lat=47.3978, lon=8.5456),
            alt_m=0.0 if not self._armed else 20.0,
            battery_pct=88.0,
            wind_mps=3.0,
            gps_fix=True,
            link_ok=True,
            armed=self._armed,
        )

    def arm(self) -> None:
        self.armed_called = True
        self._armed = True

    def takeoff(self, alt_m: float, timeout_s: float = 45.0) -> None:
        self._landed = "IN_AIR"

    def upload_and_start_mission(
        self, waypoints: list[Waypoint], *, capture_photos: bool = False
    ) -> None:
        return None

    def mission_progress(self) -> tuple[int, int]:
        return (1, 1)

    def is_mission_finished(self) -> bool:
        return True

    def hold(self) -> None:
        return None

    def start_mission(self) -> None:
        return None

    def goto_location(self, lat: float, lon: float, alt_m: float) -> None:
        return None

    def land(self) -> None:
        self._armed = False
        self._landed = "ON_GROUND"

    def return_to_launch(self) -> None:
        self._armed = False
        self._landed = "ON_GROUND"

    def landed_state(self) -> str:
        return self._landed

    def flight_mode(self) -> str:
        return "HOLD"

    def close(self) -> None:
        return None


class _FakeVisionCaller:
    def __init__(self) -> None:
        self.calls = 0

    def inspect_bytes(self, image_bytes: bytes, mime_type: str = "image/jpeg"):
        self.calls += 1
        return (
            '{"people_count": 2, "vehicle_count": 4, "two_wheeler_count": 0, '
            '"total_objects": 6, "lighting": "bright", '
            '"scene_summary": "Normal yard traffic.", '
            '"anomaly_detected": false, "recommended_action": "CONTINUE"}',
            100,
            40,
        )


def _airspace() -> AirspaceConfig:
    return AirspaceConfig(
        site_name="Test Yard",
        home=GeoPoint(lat=47.3977, lon=8.5456),
        boundary=GeofencePolygon(
            name="Yard",
            vertices=[
                GeoPoint(lat=47.3950, lon=8.5420),
                GeoPoint(lat=47.3950, lon=8.5495),
                GeoPoint(lat=47.4005, lon=8.5495),
                GeoPoint(lat=47.4005, lon=8.5420),
            ],
        ),
        no_fly_zones=[],
    )


def _preflight() -> TelemetryState:
    return TelemetryState(
        position=GeoPoint(lat=47.3977, lon=8.5456),
        alt_m=0.0,
        battery_pct=90.0,
        wind_mps=3.0,
        gps_fix=True,
        link_ok=True,
    )


def _sample_img(tmp_path: Path) -> str:
    p = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64), color=(100, 100, 100)).save(p, format="JPEG")
    return str(p)


def test_graph_low_risk_runs_all_4_agents_and_saves_memory(tmp_path: Path) -> None:
    store = _FakeRagStore()
    planner = PlannerAgent(store=store, llm_with_tools=_FakeToolCallingLlm(alt_m=35.0))  # type: ignore[arg-type]
    client = _FakeGraphFlightClient()
    vision = _FakeVisionCaller()
    perception = PerceptionAgent(vision_caller=vision, store=store)  # type: ignore[arg-type]

    graph = build_mission_graph(
        planner_agent=planner,
        flight_client=client,
        perception_agent=perception,
        poll_interval_s=0.0,
        log_dir=tmp_path / "logs",
    )
    out = graph.invoke(
        {
            "mission_id": "g-low",
            "instruction": "Inspect yard at 35m",
            "image_path": _sample_img(tmp_path),
            "airspace": _airspace(),
            "preflight": _preflight(),
        },
        config={"configurable": {"thread_id": "g-low"}},
    )
    assert out["status"] == "COMPLETED"
    assert client.armed_called is True
    assert vision.calls == 1
    assert len(store.memories) == 1
    assert store.memories[0][0] == "g-low"


def test_graph_blocked_stops_at_safety(tmp_path: Path) -> None:
    store = _FakeRagStore()
    planner = PlannerAgent(store=store, llm_with_tools=_FakeToolCallingLlm(alt_m=150.0))  # type: ignore[arg-type]
    client = _FakeGraphFlightClient()
    vision = _FakeVisionCaller()
    perception = PerceptionAgent(vision_caller=vision, store=store)  # type: ignore[arg-type]

    graph = build_mission_graph(
        planner_agent=planner,
        flight_client=client,
        perception_agent=perception,
        poll_interval_s=0.0,
        log_dir=tmp_path / "logs",
    )
    out = graph.invoke(
        {
            "mission_id": "g-blk",
            "instruction": "Fly at 150m",
            "image_path": _sample_img(tmp_path),
            "airspace": _airspace(),
            "preflight": _preflight(),
        },
        config={"configurable": {"thread_id": "g-blk"}},
    )
    assert out["status"] == "BLOCKED_BY_SAFETY"
    assert client.armed_called is False
    assert vision.calls == 0
    assert store.memories == []


def test_graph_high_risk_hitl_reject_and_approve(tmp_path: Path) -> None:
    for decision, expected_status, expect_armed, expect_mem in (
        (False, "REJECTED_HITL", False, 0),
        (True, "COMPLETED", True, 1),
    ):
        store = _FakeRagStore()
        planner = PlannerAgent(store=store, llm_with_tools=_FakeToolCallingLlm(alt_m=90.0))  # type: ignore[arg-type]
        client = _FakeGraphFlightClient()
        vision = _FakeVisionCaller()
        perception = PerceptionAgent(vision_caller=vision, store=store)  # type: ignore[arg-type]

        graph = build_mission_graph(
            planner_agent=planner,
            flight_client=client,
            perception_agent=perception,
            poll_interval_s=0.0,
            log_dir=tmp_path / "logs",
        )
        tid = f"g-hr-{decision}"
        cfg = {"configurable": {"thread_id": tid}}
        paused = graph.invoke(
            {
                "mission_id": tid,
                "instruction": "Inspect yard at 90m",
                "image_path": _sample_img(tmp_path),
                "airspace": _airspace(),
                "preflight": _preflight(),
            },
            config=cfg,
        )
        assert "__interrupt__" in paused
        resumed = graph.invoke(Command(resume=decision), config=cfg)
        assert resumed["status"] == expected_status
        assert client.armed_called is expect_armed
        assert len(store.memories) == expect_mem


def test_graph_saves_post_flight_memory_for_imageless_and_auto_rth_flights(
    tmp_path: Path,
) -> None:
    # 1. Image-less COMPLETED flight still persists flight memory
    store1 = _FakeRagStore()
    planner1 = PlannerAgent(store=store1, llm_with_tools=_FakeToolCallingLlm(alt_m=35.0))  # type: ignore[arg-type]
    client1 = _FakeGraphFlightClient()
    graph1 = build_mission_graph(
        planner_agent=planner1,
        flight_client=client1,
        perception_agent=None,
        poll_interval_s=0.0,
        log_dir=tmp_path / "logs1",
    )
    out1 = graph1.invoke(
        {
            "mission_id": "g-no-img",
            "instruction": "Inspect yard without image",
            "airspace": _airspace(),
            "preflight": _preflight(),
        },
        config={"configurable": {"thread_id": "g-no-img"}},
    )
    assert out1["status"] == "COMPLETED"
    assert len(store1.memories) == 1
    assert store1.memories[0][0] == "g-no-img"
    assert "COMPLETED" in store1.memories[0][1]

    # 2. AUTO_RTH_TRIGGERED flight with abort persists flight memory including RTH reason
    store2 = _FakeRagStore()
    planner2 = PlannerAgent(store=store2, llm_with_tools=_FakeToolCallingLlm(alt_m=35.0))  # type: ignore[arg-type]
    client2 = _FakeGraphFlightClient()
    graph2 = build_mission_graph(
        planner_agent=planner2,
        flight_client=client2,
        perception_agent=None,
        abort_signal=lambda: True,
        poll_interval_s=0.0,
        log_dir=tmp_path / "logs2",
    )
    out2 = graph2.invoke(
        {
            "mission_id": "g-rth-mem",
            "instruction": "Inspect yard then abort",
            "airspace": _airspace(),
            "preflight": _preflight(),
        },
        config={"configurable": {"thread_id": "g-rth-mem"}},
    )
    assert out2["status"] == "AUTO_RTH_TRIGGERED"
    assert len(store2.memories) == 1
    assert store2.memories[0][0] == "g-rth-mem"
    assert "AUTO_RTH_TRIGGERED" in store2.memories[0][1]
    assert "rth_reason=" in store2.memories[0][1]


def test_planner_enforces_sop_search_valid_citations_and_waypoint_bounds() -> None:
    store = _FakeRagStore()
    home = GeoPoint(lat=47.3977, lon=8.5456)

    # 1. Calling propose_mission_plan before search_sops fails
    class _SkipSearchLlm:
        def invoke(self, messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "propose_mission_plan",
                        "args": {
                            "waypoints_json": '[{"north_m": 20, "east_m": 0, "alt_m": 30}]',
                            "sop_citations": ["SOP-001"],
                            "rationale": "Skipped SOP search.",
                        },
                    }
                ],
            )

    with pytest.raises(PlannerError):
        PlannerAgent(store=store, llm_with_tools=_SkipSearchLlm()).plan_mission(  # type: ignore[arg-type]
            mission_id="p-skip", instruction="Fly north", home=home, max_turns=2
        )

    # 2. Fabricated SOP citation not in retrieved SOPs fails
    class _FakeCitationLlm:
        def __init__(self) -> None:
            self.turn = 0

        def invoke(self, messages):
            self.turn += 1
            if self.turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "search_sops", "args": {"query": "alt"}}],
                )
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "propose_mission_plan",
                        "args": {
                            "waypoints_json": '[{"north_m": 20, "east_m": 0, "alt_m": 30}]',
                            "sop_citations": ["SOP-999"],
                            "rationale": "Fabricated citation.",
                        },
                    }
                ],
            )

    with pytest.raises(PlannerError):
        PlannerAgent(store=store, llm_with_tools=_FakeCitationLlm()).plan_mission(  # type: ignore[arg-type]
            mission_id="p-fake-cite", instruction="Fly north", home=home, max_turns=2
        )

    # 3. Waypoint count > 20 fails
    class _TooManyWaypointsLlm:
        def __init__(self) -> None:
            self.turn = 0

        def invoke(self, messages):
            self.turn += 1
            if self.turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "search_sops", "args": {"query": "alt"}}],
                )
            many = ",".join(f'{{"north_m": {i}, "east_m": 0, "alt_m": 30}}' for i in range(1, 22))
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "propose_mission_plan",
                        "args": {
                            "waypoints_json": f"[{many}]",
                            "sop_citations": ["SOP-001"],
                            "rationale": "Too many waypoints.",
                        },
                    }
                ],
            )

    with pytest.raises(PlannerError):
        PlannerAgent(store=store, llm_with_tools=_TooManyWaypointsLlm()).plan_mission(  # type: ignore[arg-type]
            mission_id="p-21-wps", instruction="Fly north", home=home, max_turns=2
        )
