"""LangGraph 4-agent mission orchestration with MemorySaver, HITL interrupt(), and flight memory."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from skycrew.agents.executor import FlightEvent, FlightLog, _utc_now, _write_log, execute_mission
from skycrew.agents.perception import PerceptionAgent, PerceptionResult
from skycrew.agents.planner import PlannerAgent
from skycrew.agents.safety import evaluate_safety
from skycrew.models import AirspaceConfig, MissionPlan, SafetyDecision, TelemetryState
from skycrew.rag.local_store import SopStore
from skycrew.sim.mavsdk_client import FlightClient

_FLIGHT_TERMINAL_STATUSES = frozenset({"COMPLETED", "AUTO_RTH_TRIGGERED", "FAILED"})


class SkyCrewState(TypedDict, total=False):
    """Typed state passed across Planner -> Safety -> HITL -> Executor -> Perception."""

    mission_id: str
    instruction: str
    image_path: str
    airspace: AirspaceConfig
    preflight: TelemetryState
    plan: MissionPlan
    planner_tools: list[dict[str, Any]]
    safety: SafetyDecision
    human_approved: bool | None
    flight_log: FlightLog
    perception: PerceptionResult
    memory_id: str | None
    status: str


def build_flight_memory_summary(plan: MissionPlan, flight_log: FlightLog) -> str:
    """Build a concise post-flight memory summary covering outcome, RTH, and DAA events."""
    daa_stages = [e.stage for e in flight_log.events if e.stage.startswith("DAA_")]
    parts = [
        f"Flight status={flight_log.status}",
        f"instruction={plan.instruction}",
        f"waypoints={flight_log.waypoints_count}",
        f"max_alt={flight_log.max_alt_m:.1f}m",
    ]
    if flight_log.start_battery_pct is not None or flight_log.end_battery_pct is not None:
        parts.append(f"battery={flight_log.start_battery_pct}->{flight_log.end_battery_pct}%")
    if flight_log.rth_reason:
        parts.append(f"rth_reason={flight_log.rth_reason}")
    if daa_stages:
        parts.append(f"daa_events={','.join(daa_stages)}")
    return " | ".join(parts)


def record_flight_memory(
    store: SopStore | None,
    plan: MissionPlan,
    flight_log: FlightLog,
) -> str | None:
    """Persist concise post-flight mission memory for terminal flights (including image-less & RTH/DAA)."""
    if store is None or flight_log.status not in _FLIGHT_TERMINAL_STATUSES:
        return None
    summary = build_flight_memory_summary(plan, flight_log)
    daa_stages = [e.stage for e in flight_log.events if e.stage.startswith("DAA_")]
    return store.save_mission_memory(
        mission_id=plan.mission_id,
        summary=summary,
        metadata={
            "status": flight_log.status,
            "rth_reason": flight_log.rth_reason or "",
            "daa_events": daa_stages,
            "max_alt_m": flight_log.max_alt_m,
        },
    )


def build_rejected_flight_log(
    plan: MissionPlan,
    safety: SafetyDecision,
    *,
    address: str = "unconnected",
    log_dir: Path = Path("data/flight_logs"),
) -> FlightLog:
    """Create and persist a FlightLog for a safety-blocked or HITL-rejected mission without arming."""
    now = _utc_now()
    if not safety.approved_to_fly:
        log = FlightLog(
            mission_id=plan.mission_id,
            mavsdk_address=address,
            status="ABORTED_SAFETY",
            started_at=now,
            ended_at=now,
            waypoints_count=len(plan.waypoints),
            events=[
                FlightEvent(
                    timestamp=now,
                    stage="ABORTED_SAFETY",
                    detail="Mission blocked by deterministic Safety Agent; aircraft never armed",
                    data={"blocking_reasons": safety.blocking_reasons},
                )
            ],
        )
    else:
        log = FlightLog(
            mission_id=plan.mission_id,
            mavsdk_address=address,
            status="REJECTED_HITL",
            rth_reason="Operator did not approve high-risk mission",
            started_at=now,
            ended_at=now,
            waypoints_count=len(plan.waypoints),
            events=[
                FlightEvent(
                    timestamp=now,
                    stage="REJECTED_HITL",
                    detail="High-risk mission lacked human operator approval; aircraft never armed",
                    data={"high_risk_reasons": safety.high_risk_reasons},
                )
            ],
        )
    _write_log(log, log_dir)
    return log


def build_mission_graph(
    *,
    planner_agent: PlannerAgent,
    flight_client: FlightClient | None = None,
    flight_client_factory: Callable[[], FlightClient] | None = None,
    perception_agent: PerceptionAgent | None = None,
    memory_store: SopStore | None = None,
    px4_lock: threading.Lock | None = None,
    abort_signal: Callable[[], bool] | None = None,
    max_low_risk_route_m: float | None = None,
    max_low_risk_waypoints: int | None = None,
    min_battery_rth_pct: float = 30.0,
    poll_interval_s: float = 0.5,
    mission_timeout_s: float = 240.0,
    rth_timeout_s: float = 180.0,
    log_dir: Path = Path("data/flight_logs"),
    checkpointer: Any | None = None,
    obstacle_source: Any | None = None,
):
    """Compile the 4-agent LangGraph StateGraph with deterministic Safety and HITL interrupt."""
    if flight_client is None and flight_client_factory is None:
        raise ValueError("Either flight_client or flight_client_factory must be provided.")

    resolved_memory_store: SopStore | None = (
        memory_store
        or getattr(perception_agent, "store", None)
        or getattr(planner_agent, "store", None)
    )

    def planner_node(state: SkyCrewState) -> dict[str, Any]:
        airspace = state["airspace"]
        plan, tool_events = planner_agent.plan_mission(
            mission_id=state["mission_id"],
            instruction=state["instruction"],
            home=airspace.home,
        )
        return {"plan": plan, "planner_tools": tool_events, "status": "PLANNED"}

    def safety_node(state: SkyCrewState) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if max_low_risk_route_m is not None:
            kwargs["max_low_risk_route_m"] = max_low_risk_route_m
        if max_low_risk_waypoints is not None:
            kwargs["max_low_risk_waypoints"] = max_low_risk_waypoints
        decision = evaluate_safety(state["plan"], state["preflight"], state["airspace"], **kwargs)
        status = "SAFETY_PASSED" if decision.approved_to_fly else "BLOCKED_BY_SAFETY"
        return {"safety": decision, "status": status}

    def route_after_safety(state: SkyCrewState) -> str:
        decision = state["safety"]
        if not decision.approved_to_fly:
            return END
        if decision.requires_human_approval:
            return "hitl_approval"
        return "executor"

    def hitl_approval_node(state: SkyCrewState) -> dict[str, Any]:
        decision = state["safety"]
        plan = state["plan"]
        approved = interrupt(
            {
                "mission_id": state["mission_id"],
                "risk_level": decision.risk_level,
                "high_risk_reasons": decision.high_risk_reasons,
                "waypoints": [wp.model_dump() for wp in plan.waypoints],
                "sop_citations": plan.sop_citations,
            }
        )
        return {"human_approved": bool(approved)}

    def executor_node(state: SkyCrewState) -> dict[str, Any]:
        plan = state["plan"]
        safety = state["safety"]
        human_approved = state.get("human_approved")

        # Never connect to PX4 when blocked by safety or rejected at HITL
        if flight_client is None and (
            not safety.approved_to_fly
            or (safety.requires_human_approval and human_approved is not True)
        ):
            rejected_log = build_rejected_flight_log(plan, safety, log_dir=log_dir)
            return {"flight_log": rejected_log, "status": rejected_log.status}

        lock_ctx = px4_lock if px4_lock is not None else contextlib.nullcontext()
        with lock_ctx:
            if flight_client is not None:
                active_client = flight_client
                owns_client = False
            else:
                assert flight_client_factory is not None
                active_client = flight_client_factory()
                owns_client = True

            try:
                if owns_client:
                    active_client.connect(timeout_s=30.0)
                flight_log = execute_mission(
                    active_client,
                    plan,
                    safety,
                    human_approved=human_approved,
                    abort_signal=abort_signal,
                    airspace=state.get("airspace"),
                    obstacle_source=obstacle_source,
                    min_battery_rth_pct=min_battery_rth_pct,
                    poll_interval_s=poll_interval_s,
                    mission_timeout_s=mission_timeout_s,
                    rth_timeout_s=rth_timeout_s,
                    log_dir=log_dir,
                )
            finally:
                if owns_client:
                    with contextlib.suppress(Exception):
                        active_client.close()
        return {"flight_log": flight_log, "status": flight_log.status}

    def route_after_executor(state: SkyCrewState) -> str:
        flight_log = state["flight_log"]
        if (
            flight_log.status == "COMPLETED"
            and state.get("image_path")
            and perception_agent is not None
        ):
            return "perception"
        if flight_log.status in _FLIGHT_TERMINAL_STATUSES and resolved_memory_store is not None:
            return "record_memory"
        return END

    def record_memory_node(state: SkyCrewState) -> dict[str, Any]:
        mem_id = record_flight_memory(resolved_memory_store, state["plan"], state["flight_log"])
        return {"memory_id": mem_id}

    def perception_node(state: SkyCrewState) -> dict[str, Any]:
        assert perception_agent is not None
        res = perception_agent.inspect_image(
            Path(state["image_path"]),
            mission_id=state["mission_id"],
            save_memory=True,
        )
        return {"perception": res, "memory_id": res.memory_id, "status": "COMPLETED"}

    builder = StateGraph(SkyCrewState)
    builder.add_node("planner", planner_node)
    builder.add_node("safety", safety_node)
    builder.add_node("hitl_approval", hitl_approval_node)
    builder.add_node("executor", executor_node)
    builder.add_node("record_memory", record_memory_node)
    builder.add_node("perception", perception_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "safety")
    builder.add_conditional_edges(
        "safety",
        route_after_safety,
        {"hitl_approval": "hitl_approval", "executor": "executor", END: END},
    )
    builder.add_edge("hitl_approval", "executor")
    builder.add_conditional_edges(
        "executor",
        route_after_executor,
        {"perception": "perception", "record_memory": "record_memory", END: END},
    )
    builder.add_edge("record_memory", END)
    builder.add_edge("perception", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
