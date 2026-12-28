"""SkyCrew CLI — end-to-end 4-agent drone mission runner with HITL & LangSmith tracing."""

from __future__ import annotations

import argparse
import contextlib
import math
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command
from langsmith import Client as LangSmithClient
from langsmith import tracing_context

from skycrew.agents.executor import make_simulated_obstacle_source
from skycrew.agents.perception import PerceptionAgent
from skycrew.agents.planner import PlannerAgent
from skycrew.config import (
    LlmConfig,
    RagConfig,
    load_config,
    load_optional_tracing_config,
    verify_langsmith_connection,
)
from skycrew.graph import build_mission_graph
from skycrew.models import AirspaceConfig, GeofencePolygon, GeoPoint
from skycrew.rag.local_store import build_sop_store
from skycrew.sim.mavsdk_client import MavsdkClient


def _offset_point(origin: GeoPoint, north_m: float, east_m: float) -> GeoPoint:
    lat = origin.lat + (north_m / 6_371_000.0) * (180.0 / math.pi)
    lon = origin.lon + (east_m / (6_371_000.0 * math.cos(math.radians(origin.lat)))) * (
        180.0 / math.pi
    )
    return GeoPoint(lat=round(lat, 7), lon=round(lon, 7))


def _default_site_airspace(home: GeoPoint, cfg: Any) -> AirspaceConfig:
    # 500m x 500m geofence around PX4 home + one off-path substation NFZ in the south-west corner
    boundary = GeofencePolygon(
        name="PX4 Operations Yard",
        vertices=[
            _offset_point(home, -250.0, -250.0),
            _offset_point(home, -250.0, 250.0),
            _offset_point(home, 250.0, 250.0),
            _offset_point(home, 250.0, -250.0),
        ],
    )
    sw_nfz = GeofencePolygon(
        name="South-West Substation NFZ",
        vertices=[
            _offset_point(home, -160.0, -160.0),
            _offset_point(home, -160.0, -90.0),
            _offset_point(home, -90.0, -90.0),
            _offset_point(home, -90.0, -160.0),
        ],
    )
    return AirspaceConfig(
        site_name="PX4 SITL Yard",
        home=home,
        boundary=boundary,
        no_fly_zones=[sw_nfz],
        max_alt_m=cfg.max_altitude_m,
        high_risk_alt_m=cfg.high_risk_altitude_m,
        min_battery_pct=cfg.min_battery_pct,
        high_risk_battery_pct=cfg.high_risk_battery_pct,
        max_wind_mps=cfg.max_wind_mps,
    )


def _fetch_trace_url(ls_client: LangSmithClient, run_id: uuid.UUID, project_name: str) -> str:
    ls_client.flush()
    for _ in range(5):
        try:
            run = ls_client.read_run(run_id)
            if getattr(run, "url", None):
                return str(run.url)
        except Exception:
            time.sleep(1.0)
    return f"{ls_client.api_url} (project={project_name}, run_id={run_id})"


def _run_mission_cmd(args: argparse.Namespace) -> int:
    cfg = load_config()
    tracing_cfg = load_optional_tracing_config()
    ls_client: LangSmithClient | None = None
    ls_project = cfg.langsmith_project
    if tracing_cfg is not None:
        verify_langsmith_connection(tracing_cfg)
        ls_project = tracing_cfg.langsmith_project
        ls_client = LangSmithClient(
            api_key=tracing_cfg.langsmith_api_key,
            api_url=tracing_cfg.langsmith_endpoint,
        )

    image_path: Path | None = None
    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(f"Inspection image not found: {image_path}")

    llm_cfg = LlmConfig(gemini_api_key=cfg.gemini_api_key, gemini_model=cfg.gemini_model)
    rag_cfg = (
        RagConfig(pinecone_api_key=cfg.pinecone_api_key, pinecone_index=cfg.pinecone_index)
        if cfg.sop_store_backend == "pinecone"
        else None
    )

    store = build_sop_store(llm_cfg=llm_cfg, rag_cfg=rag_cfg)
    planner = PlannerAgent(store=store, llm_cfg=llm_cfg)
    perception = (
        PerceptionAgent(store=store, llm_cfg=llm_cfg, langsmith_client=ls_client)
        if image_path is not None
        else None
    )

    mission_id = args.mission_id or f"msn-{uuid.uuid4().hex[:8]}"
    rth_floor = args.min_battery_rth if args.min_battery_rth is not None else cfg.min_battery_pct

    print(f"[SkyCrew] Connecting to PX4 SITL at {cfg.mavsdk_address} ...")
    client = MavsdkClient(cfg.mavsdk_address)
    try:
        client.connect(timeout_s=30.0, ready_timeout_s=45.0)
        home = client.get_home()
        preflight = client.read_telemetry()
        airspace = _default_site_airspace(home, cfg)
        print(
            f"[SkyCrew] PX4 ready | home=({home.lat:.6f}, {home.lon:.6f}) "
            f"| battery={preflight.battery_pct:.1f}% | gps_fix={preflight.gps_fix}"
        )

        obs_source = (
            make_simulated_obstacle_source(home) if getattr(args, "sim_obstacle", False) else None
        )
        graph = build_mission_graph(
            planner_agent=planner,
            flight_client=client,
            perception_agent=perception,
            min_battery_rth_pct=rth_floor,
            obstacle_source=obs_source,
        )

        run_id = uuid.uuid4()
        graph_cfg: dict[str, Any] = {
            "configurable": {"thread_id": mission_id},
            "run_id": run_id,
            "run_name": f"skycrew_mission_{mission_id}",
        }

        state_input: dict[str, Any] = {
            "mission_id": mission_id,
            "instruction": args.instruction,
            "airspace": airspace,
            "preflight": preflight,
        }
        if image_path is not None:
            state_input["image_path"] = str(image_path)

        trace_ctx = (
            tracing_context(
                client=ls_client,
                project_name=ls_project,
                enabled=True,
                tags=[f"mission:{mission_id}"],
            )
            if ls_client is not None
            else contextlib.nullcontext()
        )
        with trace_ctx:
            result = graph.invoke(state_input, config=graph_cfg)

            if "__interrupt__" in result:
                payload = result["__interrupt__"][0].value
                print("\n[SkyCrew HITL] HIGH-RISK MISSION PAUSED FOR OPERATOR APPROVAL")
                print(f"  Mission ID : {payload['mission_id']}")
                print(f"  Risk Level : {payload['risk_level']}")
                print(f"  Reasons    : {payload['high_risk_reasons']}")
                print(f"  Citations  : {payload['sop_citations']}")
                print(f"  Waypoints  : {len(payload['waypoints'])}")

                if args.decision == "approve":
                    approved = True
                    print("  Operator Decision (--decision): APPROVE")
                elif args.decision == "reject":
                    approved = False
                    print("  Operator Decision (--decision): REJECT")
                else:
                    ans = input("  Approve flight? [y/N]: ").strip().lower()
                    approved = ans in ("y", "yes")

                resume_run_id = uuid.uuid4()
                graph_cfg["run_id"] = resume_run_id
                result = graph.invoke(Command(resume=approved), config=graph_cfg)
                trace_url = (
                    _fetch_trace_url(ls_client, resume_run_id, ls_project)
                    if ls_client is not None
                    else "disabled (opt-in)"
                )
            else:
                trace_url = (
                    _fetch_trace_url(ls_client, run_id, ls_project)
                    if ls_client is not None
                    else "disabled (opt-in)"
                )

        print("\n=== SKYCREW MISSION SUMMARY ===")
        print(f"Mission ID   : {mission_id}")
        print(f"Final Status : {result.get('status')}")
        if "planner_tools" in result:
            print(f"Planner Tools: {result['planner_tools']}")
        if "plan" in result:
            print(f"SOP Citations: {result['plan'].sop_citations}")
        if "safety" in result:
            s = result["safety"]
            print(
                f"Safety Gate  : risk={s.risk_level} approved={s.approved_to_fly} "
                f"hitl={s.requires_human_approval} dist={s.total_distance_m}m"
            )
        if "flight_log" in result:
            fl = result["flight_log"]
            print(
                f"Flight Log   : status={fl.status} max_alt={fl.max_alt_m}m events={[e.stage for e in fl.events]}"
            )
        if "perception" in result:
            pr = result["perception"]
            print(
                f"Perception   : valid_json={pr.valid_json} memory_id={pr.memory_id} output={pr.output.model_dump() if pr.output else None}"
            )
        print(f"LangSmith URL: {trace_url}")
        return 0
    finally:
        client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="skycrew", description="SkyCrew Multi-Agent Drone Copilot CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    m_cmd = sub.add_parser(
        "mission", help="Plan, safety-check, approve, fly in PX4 SITL, and inspect."
    )
    m_cmd.add_argument("instruction", help="Plain-English mission instruction")
    m_cmd.add_argument(
        "--image",
        required=False,
        default=None,
        help="Optional path to aerial inspection image (e.g. VisDrone frame)",
    )
    m_cmd.add_argument(
        "--decision",
        choices=("approve", "reject"),
        default=None,
        help="Non-interactive HITL decision",
    )
    m_cmd.add_argument("--mission-id", default=None)
    m_cmd.add_argument("--min-battery-rth", type=float, default=None)
    m_cmd.add_argument(
        "--sim-obstacle",
        action="store_true",
        help="Inject one scripted obstacle labelled 'simulated' into the 4D DAA loop.",
    )

    args = parser.parse_args(argv)
    if args.command == "mission":
        return _run_mission_cmd(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
