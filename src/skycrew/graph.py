"""LangGraph 4-agent mission orchestration with MemorySaver + HITL interrupt()."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from skycrew.agents.executor import FlightLog, execute_mission
from skycrew.agents.perception import PerceptionAgent, PerceptionResult
from skycrew.agents.planner import PlannerAgent
from skycrew.agents.safety import evaluate_safety
from skycrew.models import AirspaceConfig, MissionPlan, SafetyDecision, TelemetryState
from skycrew.sim.mavsdk_client import FlightClient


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
    status: str


def build_mission_graph(
    *,
    planner_agent: PlannerAgent,
    flight_client: FlightClient,
    perception_agent: PerceptionAgent | None = None,
    min_battery_rth_pct: float = 30.0,
    poll_interval_s: float = 0.5,
    mission_timeout_s: float = 240.0,
    rth_timeout_s: float = 180.0,
    log_dir: Path = Path("data/flight_logs"),
    checkpointer: Any | None = None,
    obstacle_source: Any | None = None,
):
    """Compile the 4-agent LangGraph StateGraph with deterministic Safety and HITL interrupt."""

    def planner_node(state: SkyCrewState) -> dict[str, Any]:
        airspace = state["airspace"]
        plan, tool_events = planner_agent.plan_mission(
            mission_id=state["mission_id"],
            instruction=state["instruction"],
            home=airspace.home,
        )
        return {"plan": plan, "planner_tools": tool_events, "status": "PLANNED"}

    def safety_node(state: SkyCrewState) -> dict[str, Any]:
        decision = evaluate_safety(state["plan"], state["preflight"], state["airspace"])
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
        flight_log = execute_mission(
            flight_client,
            state["plan"],
            state["safety"],
            human_approved=state.get("human_approved"),
            airspace=state.get("airspace"),
            obstacle_source=obstacle_source,
            min_battery_rth_pct=min_battery_rth_pct,
            poll_interval_s=poll_interval_s,
            mission_timeout_s=mission_timeout_s,
            rth_timeout_s=rth_timeout_s,
            log_dir=log_dir,
        )
        return {"flight_log": flight_log, "status": flight_log.status}

    def route_after_executor(state: SkyCrewState) -> str:
        flight_log = state["flight_log"]
        if flight_log.status != "COMPLETED":
            return END
        if state.get("image_path") and perception_agent is not None:
            return "perception"
        return END

    def perception_node(state: SkyCrewState) -> dict[str, Any]:
        assert perception_agent is not None
        res = perception_agent.inspect_image(
            Path(state["image_path"]),
            mission_id=state["mission_id"],
            save_memory=True,
        )
        return {"perception": res, "status": "COMPLETED"}

    builder = StateGraph(SkyCrewState)
    builder.add_node("planner", planner_node)
    builder.add_node("safety", safety_node)
    builder.add_node("hitl_approval", hitl_approval_node)
    builder.add_node("executor", executor_node)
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
        {"perception": "perception", END: END},
    )
    builder.add_edge("perception", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
