"""Headless FastAPI service for SkyCrew SOP RAG, async Mission Copilot, DAA, Sites, Exporters, and Audit.

Authentication:
- `GET /` (JSON service descriptor) and `GET /health` are public.
- Every operational API endpoint requires `X-API-Key` matching `SKYCREW_API_KEY` (fail-fast if unset).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hmac
import math
import os
import re
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.responses import PlainTextResponse, Response
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from langsmith import Client as LangSmithClient
from langsmith import tracing_context
from pydantic import BaseModel, Field

from skycrew import __version__
from skycrew.agents.executor import make_simulated_obstacle_source
from skycrew.agents.perception import PerceptionAgent, get_process_rss_mb
from skycrew.agents.planner import PlannerAgent
from skycrew.agents.safety import evaluate_safety
from skycrew.config import (
    LlmConfig,
    TracingConfig,
    load_api_config,
    load_config,
    load_executor_config,
    load_safety_limits,
    load_tracing_config,
    verify_langsmith_connection,
)
from skycrew.exporters import (
    export_dji_wpml_kmz,
    export_geojson,
    export_mavlink_waypoints,
    export_qgc_plan,
    export_ros2_nav_path,
)
from skycrew.graph import build_mission_graph
from skycrew.models import (
    AirspaceConfig,
    GeofencePolygon,
    GeoPoint,
    MissionPlan,
    TelemetryState,
    Waypoint,
)
from skycrew.rag.local_store import SopStore, build_sop_store
from skycrew.rag.qa import RagAnswer, SopRagAssistant
from skycrew.sim.mavsdk_client import FlightClient, MavsdkClient
from skycrew.sites.presets import SitePreset
from skycrew.storage import SkyCrewStore
from skycrew.telemetry_cost import GLOBAL_COST_TRACKER

MISSION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$"
_MISSION_ID_RE = re.compile(MISSION_ID_PATTERN)
MAX_IMAGE_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MiB


class SopQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class PlanCheckRequest(BaseModel):
    instruction: str = Field(..., min_length=3, max_length=1000)
    mission_id: str | None = Field(
        default=None, min_length=2, max_length=64, pattern=MISSION_ID_PATTERN
    )
    site_id: str | None = None
    home_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    home_lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    battery_pct: float = Field(default=85.0, ge=0.0, le=100.0)
    wind_mps: float = Field(default=4.0, ge=0.0, le=50.0)


class StartMissionRequest(BaseModel):
    instruction: str = Field(..., min_length=3, max_length=1000)
    mission_id: str | None = Field(
        default=None, min_length=2, max_length=64, pattern=MISSION_ID_PATTERN
    )
    site_id: str | None = Field(default=None, min_length=2, max_length=64)
    image_base64: str | None = None
    min_battery_rth: float | None = Field(default=None, ge=0.0, le=100.0)
    sim_obstacle: bool = False


class MissionDecisionRequest(BaseModel):
    approved: bool


@dataclass
class _MissionRecord:
    mission_id: str
    instruction: str
    status: str
    created_at: str
    updated_at: str
    site_id: str = "px4_sitl_yard"
    image_path: str = ""
    min_battery_rth: float | None = None
    sim_obstacle: bool = False
    planner_tools: list[dict[str, Any]] | None = None
    plan: dict[str, Any] | None = None
    safety: dict[str, Any] | None = None
    interrupt_payload: dict[str, Any] | None = None
    human_approved: bool | None = None
    flight_log: dict[str, Any] | None = None
    perception: dict[str, Any] | None = None
    langsmith_run_id: str | None = None
    langsmith_trace_url: str | None = None
    error: str | None = None
    # Internal runtime objects for resuming a paused LangGraph HITL mission
    graph: Any | None = field(default=None, repr=False)
    graph_cfg: dict[str, Any] | None = field(default=None, repr=False)
    flight_client: FlightClient | None = field(default=None, repr=False)
    ls_client: LangSmithClient | None = field(default=None, repr=False)
    ls_project: str = "skycrew"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _offset_point(origin: GeoPoint, north_m: float, east_m: float) -> GeoPoint:
    lat = origin.lat + (north_m / 6_371_000.0) * (180.0 / math.pi)
    lon = origin.lon + (east_m / (6_371_000.0 * math.cos(math.radians(origin.lat)))) * (
        180.0 / math.pi
    )
    return GeoPoint(lat=round(lat, 7), lon=round(lon, 7))


def _default_site_airspace(home: GeoPoint, limits: Any) -> AirspaceConfig:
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
        max_alt_m=limits.max_altitude_m,
        high_risk_alt_m=limits.high_risk_altitude_m,
        min_battery_pct=limits.min_battery_pct,
        high_risk_battery_pct=limits.high_risk_battery_pct,
        max_wind_mps=limits.max_wind_mps,
    )


def _fetch_trace_url(
    ls_client: LangSmithClient | None,
    run_id: uuid.UUID,
    project_name: str,
) -> str | None:
    if ls_client is None:
        return None
    with contextlib.suppress(Exception):
        ls_client.flush()
    for _ in range(5):
        try:
            run = ls_client.read_run(run_id)
            if getattr(run, "url", None):
                return str(run.url)
        except Exception:
            time.sleep(0.5)
    return f"{ls_client.api_url} (project={project_name}, run_id={run_id})"


def _serialize_mission(rec: _MissionRecord) -> dict[str, Any]:
    return {
        "mission_id": rec.mission_id,
        "site_id": rec.site_id,
        "instruction": rec.instruction,
        "status": rec.status,
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
        "sim_obstacle": rec.sim_obstacle,
        "planner_tools": rec.planner_tools,
        "plan": rec.plan,
        "safety": rec.safety,
        "interrupt_payload": rec.interrupt_payload,
        "human_approved": rec.human_approved,
        "flight_log": rec.flight_log,
        "perception": rec.perception,
        "langsmith_run_id": rec.langsmith_run_id,
        "langsmith_trace_url": rec.langsmith_trace_url,
        "error": rec.error,
    }


def _decode_upload(mission_id: str, image_base64: str) -> str:
    if not _MISSION_ID_RE.match(mission_id):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid mission_id format.",
        )
    payload = image_base64.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    max_encoded_chars = ((MAX_IMAGE_UPLOAD_BYTES + 2) // 3) * 4 + 64
    if len(payload) > max_encoded_chars:
        raise HTTPException(
            status_code=413,
            detail=f"image_base64 exceeds maximum allowed decoded size of {MAX_IMAGE_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image_base64 payload: {exc}",
        ) from exc
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="image_base64 decoded to empty bytes.",
        )
    if len(raw) > MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Decoded image ({len(raw)} bytes) exceeds {MAX_IMAGE_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    upload_dir = (Path(tempfile.gettempdir()) / "skycrew_uploads").resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    out_path = (upload_dir / f"{mission_id}.jpg").resolve()
    if out_path.parent != upload_dir:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid upload path.",
        )
    out_path.write_bytes(raw)
    return str(out_path)


def _resolve_db_path(db_path: Path | None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_db = os.environ.get("SKYCREW_DB_PATH", "").strip()
    if env_db:
        return Path(env_db)
    return Path(tempfile.gettempdir()) / "skycrew_state.db"


def _apply_safety_limits(airspace: AirspaceConfig, limits: Any) -> AirspaceConfig:
    return airspace.model_copy(
        update={
            "max_alt_m": limits.max_altitude_m,
            "high_risk_alt_m": limits.high_risk_altitude_m,
            "min_battery_pct": limits.min_battery_pct,
            "high_risk_battery_pct": limits.high_risk_battery_pct,
            "max_wind_mps": limits.max_wind_mps,
        }
    )


def create_app(
    *,
    api_key: str | None = None,
    sop_store: SopStore | None = None,
    rag_assistant: Any | None = None,
    planner_agent: Any | None = None,
    flight_client_factory: Callable[[], FlightClient] | None = None,
    perception_agent: Any | None = None,
    langsmith_client: LangSmithClient | None = None,
    enable_tracing: bool = True,
    db_path: Path | None = None,
) -> FastAPI:
    """FastAPI application factory (fails fast if SKYCREW_API_KEY is missing)."""
    resolved_key = api_key if api_key is not None else load_api_config().api_key
    store = SkyCrewStore(_resolve_db_path(db_path))
    missions: dict[str, _MissionRecord] = {}
    missions_lock = threading.Lock()
    singletons_lock = threading.Lock()
    px4_lock = threading.Lock()
    flight_log_dir = Path(tempfile.gettempdir()) / "skycrew_flight_logs"
    flight_log_dir.mkdir(parents=True, exist_ok=True)

    def _get_sop_store(llm_cfg: LlmConfig | None = None) -> SopStore:
        nonlocal sop_store
        if sop_store is None:
            sop_store = build_sop_store(llm_cfg=llm_cfg)
        return sop_store

    def _get_rag() -> SopRagAssistant:
        nonlocal rag_assistant
        with singletons_lock:
            if rag_assistant is None:
                cfg = load_config(required=("llm", "langsmith"))
                llm_cfg = LlmConfig(gemini_api_key=cfg.gemini_api_key, gemini_model=cfg.gemini_model)
                tracing_cfg = TracingConfig(
                    langsmith_api_key=cfg.langsmith_api_key,
                    langsmith_project=cfg.langsmith_project,
                    langsmith_endpoint=cfg.langsmith_endpoint,
                )
                store_rag = _get_sop_store(llm_cfg=llm_cfg)
                rag_assistant = SopRagAssistant(
                    store=store_rag,
                    llm_cfg=llm_cfg,
                    tracing_cfg=tracing_cfg,
                    verify_tracing=True,
                )
            return rag_assistant

    def _get_planner() -> PlannerAgent:
        nonlocal planner_agent
        with singletons_lock:
            if planner_agent is None:
                cfg = load_config(required=("llm",))
                llm_cfg = LlmConfig(gemini_api_key=cfg.gemini_api_key, gemini_model=cfg.gemini_model)
                store_rag = _get_sop_store(llm_cfg=llm_cfg)
                planner_agent = PlannerAgent(store=store_rag, llm_cfg=llm_cfg)
            return planner_agent

    def _get_perception(ls_client: LangSmithClient | None) -> Any:
        nonlocal perception_agent
        with singletons_lock:
            if perception_agent is None:
                cfg = load_config(required=("llm",))
                llm_cfg = LlmConfig(gemini_api_key=cfg.gemini_api_key, gemini_model=cfg.gemini_model)
                store_rag = _get_sop_store(llm_cfg=llm_cfg)
                perception_agent = PerceptionAgent(
                    store=store_rag,
                    llm_cfg=llm_cfg,
                    langsmith_client=ls_client,
                )
            return perception_agent

    def _get_langsmith() -> tuple[LangSmithClient | None, str]:
        if not enable_tracing:
            return None, "skycrew"
        if langsmith_client is not None:
            return langsmith_client, "skycrew"
        tracing_cfg = load_tracing_config()
        verify_langsmith_connection(tracing_cfg)
        client = LangSmithClient(
            api_key=tracing_cfg.langsmith_api_key,
            api_url=tracing_cfg.langsmith_endpoint,
        )
        return client, tracing_cfg.langsmith_project

    def _make_flight_client() -> FlightClient:
        if flight_client_factory is not None:
            return flight_client_factory()
        exec_cfg = load_executor_config()
        return MavsdkClient(exec_cfg.mavsdk_address)

    def _tracing_ctx(ls_client: LangSmithClient | None, project: str, mission_id: str):
        if not enable_tracing or ls_client is None:
            return contextlib.nullcontext()
        return tracing_context(
            client=ls_client,
            project_name=project,
            enabled=True,
            tags=[f"mission:{mission_id}", "source:api"],
        )

    def _apply_terminal_result(
        rec: _MissionRecord,
        result: dict[str, Any],
        ls_client: LangSmithClient | None,
        run_id: uuid.UUID,
        project_name: str,
    ) -> None:
        if "planner_tools" in result:
            rec.planner_tools = result["planner_tools"]
        if "plan" in result and result["plan"] is not None:
            rec.plan = result["plan"].model_dump()
        if "safety" in result and result["safety"] is not None:
            rec.safety = result["safety"].model_dump()
        if "flight_log" in result and result["flight_log"] is not None:
            rec.flight_log = result["flight_log"].model_dump()
        if "perception" in result and result["perception"] is not None:
            rec.perception = result["perception"].model_dump()
        rec.status = str(result.get("status", "COMPLETED"))
        rec.langsmith_run_id = str(run_id)
        rec.langsmith_trace_url = _fetch_trace_url(ls_client, run_id, project_name)
        rec.updated_at = _utc_now_iso()

    def _resolve_flight_airspace(site_id: str, home: GeoPoint, limits: Any) -> AirspaceConfig:
        site = store.get_site(site_id) or store.get_active_site()
        if (
            abs(home.lat - site.airspace.home.lat) < 0.01
            and abs(home.lon - site.airspace.home.lon) < 0.01
        ):
            return _apply_safety_limits(site.airspace, limits)
        return _default_site_airspace(home, limits)

    def _run_mission_worker(mission_id: str) -> None:
        flight_client: FlightClient | None = None
        keep_client_open = False
        try:
            with missions_lock:
                rec = missions[mission_id]
                instruction = rec.instruction
                image_path = rec.image_path
                min_battery_rth = rec.min_battery_rth
                site_id = rec.site_id
                sim_obstacle = rec.sim_obstacle

            print(f"[SkyCrew API] mission={mission_id} starting PLANNING", flush=True)
            limits = load_safety_limits()
            rth_floor = min_battery_rth if min_battery_rth is not None else limits.min_battery_pct
            ls_client, ls_project = _get_langsmith()
            planner = _get_planner()
            perc = _get_perception(ls_client) if image_path else perception_agent

            with px4_lock:
                flight_client = _make_flight_client()
                print(
                    f"[SkyCrew API] mission={mission_id} connecting to PX4 at {getattr(flight_client, 'address', 'custom')}",
                    flush=True,
                )
                flight_client.connect(timeout_s=30.0)
                home = flight_client.get_home()
                preflight = flight_client.read_telemetry()

            airspace = _resolve_flight_airspace(site_id, home, limits)
            obs_source = make_simulated_obstacle_source(home) if sim_obstacle else None
            graph = build_mission_graph(
                planner_agent=planner,
                flight_client=flight_client,
                perception_agent=perc,
                min_battery_rth_pct=rth_floor,
                log_dir=flight_log_dir,
                checkpointer=MemorySaver(),
                obstacle_source=obs_source,
            )
            run_id = uuid.uuid4()
            graph_cfg: dict[str, Any] = {
                "configurable": {"thread_id": mission_id},
                "run_id": run_id,
                "run_name": f"skycrew_api_mission_{mission_id}",
            }
            state_input: dict[str, Any] = {
                "mission_id": mission_id,
                "instruction": instruction,
                "airspace": airspace,
                "preflight": preflight,
            }
            if image_path:
                state_input["image_path"] = image_path

            with px4_lock, _tracing_ctx(ls_client, ls_project, mission_id):
                result = graph.invoke(state_input, config=graph_cfg)

            if "__interrupt__" in result:
                payload = result["__interrupt__"][0].value
                trace_url = _fetch_trace_url(ls_client, run_id, ls_project)
                with missions_lock:
                    rec = missions[mission_id]
                    if "planner_tools" in result:
                        rec.planner_tools = result["planner_tools"]
                    if "plan" in result and result["plan"] is not None:
                        rec.plan = result["plan"].model_dump()
                    if "safety" in result and result["safety"] is not None:
                        rec.safety = result["safety"].model_dump()
                    rec.interrupt_payload = payload
                    rec.status = "AWAITING_APPROVAL"
                    rec.langsmith_run_id = str(run_id)
                    rec.langsmith_trace_url = trace_url
                    rec.graph = graph
                    rec.graph_cfg = graph_cfg
                    rec.flight_client = flight_client
                    rec.ls_client = ls_client
                    rec.ls_project = ls_project
                    rec.updated_at = _utc_now_iso()
                    serialized = _serialize_mission(rec)
                store.upsert_mission(serialized, site_id=site_id)
                store.append_audit(
                    "MISSION_AWAITING_APPROVAL",
                    mission_id=mission_id,
                    actor="safety_agent",
                    detail={
                        "risk_level": (serialized.get("safety") or {}).get("risk_level"),
                        "reasons": (serialized.get("safety") or {}).get("high_risk_reasons", []),
                    },
                )
                keep_client_open = True
                print(
                    f"[SkyCrew API] mission={mission_id} paused at AWAITING_APPROVAL",
                    flush=True,
                )
            else:
                if flight_client is not None:
                    with contextlib.suppress(Exception):
                        flight_client.close()
                    flight_client = None
                with missions_lock:
                    rec = missions[mission_id]
                    _apply_terminal_result(rec, result, ls_client, run_id, ls_project)
                    serialized = _serialize_mission(rec)
                    final_status = rec.status
                store.upsert_mission(serialized, site_id=site_id)
                store.append_audit(
                    f"MISSION_{final_status}",
                    mission_id=mission_id,
                    actor="executor",
                    detail={"status": final_status},
                )
                print(
                    f"[SkyCrew API] mission={mission_id} finished status={final_status}",
                    flush=True,
                )
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            print(f"[SkyCrew API] mission={mission_id} FAILED: {err_text}", flush=True)
            with missions_lock:
                rec = missions[mission_id]
                rec.status = "FAILED"
                rec.error = err_text
                rec.updated_at = _utc_now_iso()
                serialized = _serialize_mission(rec)
                site_id = rec.site_id
            store.upsert_mission(serialized, site_id=site_id)
            store.append_audit(
                "MISSION_FAILED",
                mission_id=mission_id,
                actor="system",
                detail={"error": err_text},
            )
        finally:
            if flight_client is not None and not keep_client_open:
                with contextlib.suppress(Exception):
                    flight_client.close()

    def _resume_mission_worker(mission_id: str, approved: bool) -> None:
        flight_client: FlightClient | None = None
        try:
            with missions_lock:
                rec = missions[mission_id]
                graph = rec.graph
                graph_cfg = dict(rec.graph_cfg or {"configurable": {"thread_id": mission_id}})
                flight_client = rec.flight_client
                ls_client = rec.ls_client
                ls_project = rec.ls_project
                site_id = rec.site_id

            if graph is None:
                raise RuntimeError("Missing paused graph state for mission resume.")

            resume_run_id = uuid.uuid4()
            graph_cfg["run_id"] = resume_run_id
            print(
                f"[SkyCrew API] mission={mission_id} resuming HITL approved={approved}",
                flush=True,
            )
            with px4_lock, _tracing_ctx(ls_client, ls_project, mission_id):
                result = graph.invoke(Command(resume=approved), config=graph_cfg)

            if flight_client is not None:
                with contextlib.suppress(Exception):
                    flight_client.close()
                flight_client = None

            with missions_lock:
                rec = missions[mission_id]
                _apply_terminal_result(rec, result, ls_client, resume_run_id, ls_project)
                rec.graph = None
                rec.graph_cfg = None
                rec.flight_client = None
                serialized = _serialize_mission(rec)
                final_status = rec.status
            store.upsert_mission(serialized, site_id=site_id)
            store.append_audit(
                f"MISSION_{final_status}",
                mission_id=mission_id,
                actor="operator" if not approved else "executor",
                detail={"approved": approved, "status": final_status},
            )
            print(
                f"[SkyCrew API] mission={mission_id} resumed terminal status={final_status}",
                flush=True,
            )
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            print(f"[SkyCrew API] mission={mission_id} resume FAILED: {err_text}", flush=True)
            with missions_lock:
                rec = missions[mission_id]
                rec.status = "FAILED"
                rec.error = err_text
                rec.graph = None
                rec.graph_cfg = None
                rec.flight_client = None
                rec.updated_at = _utc_now_iso()
                serialized = _serialize_mission(rec)
                site_id = rec.site_id
            store.upsert_mission(serialized, site_id=site_id)
            store.append_audit(
                "MISSION_FAILED",
                mission_id=mission_id,
                actor="system",
                detail={"error": err_text},
            )
        finally:
            if flight_client is not None:
                with contextlib.suppress(Exception):
                    flight_client.close()

    def require_api_key(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> None:
        if not x_api_key or not hmac.compare_digest(x_api_key, resolved_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            open_clients: list[FlightClient] = []
            with missions_lock:
                for rec in missions.values():
                    if rec.flight_client is not None:
                        open_clients.append(rec.flight_client)
                        rec.flight_client = None
            for client in open_clients:
                with contextlib.suppress(Exception):
                    client.close()
            with contextlib.suppress(Exception):
                store.close()
            if sop_store is not None and hasattr(sop_store, "close"):
                with contextlib.suppress(Exception):
                    sop_store.close()

    app = FastAPI(title="SkyCrew Core API", version=__version__, lifespan=lifespan)

    @app.get("/")
    def service_root() -> dict[str, Any]:
        return {
            "service": "skycrew-core",
            "role": "headless-flight-safety-engine",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "ui": "https://github.com/aryanhood/skycrew-ai",
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "rss_mb": get_process_rss_mb(),
        }

    @app.get("/auth/check", dependencies=[Depends(require_api_key)])
    def auth_check() -> dict[str, Any]:
        return {"authenticated": True, "version": __version__}

    @app.post("/sops/query", response_model=RagAnswer, dependencies=[Depends(require_api_key)])
    def query_sops(req: SopQueryRequest) -> RagAnswer:
        return _get_rag().ask(req.query, top_k=req.top_k)

    @app.post("/missions/plan-and-check", dependencies=[Depends(require_api_key)])
    def plan_and_check(req: PlanCheckRequest) -> dict[str, Any]:
        limits = load_safety_limits()
        if req.site_id is not None:
            site = store.get_site(req.site_id)
            if site is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Site '{req.site_id}' not found.",
                )
            airspace = _apply_safety_limits(site.airspace, limits)
            home = airspace.home
            site_id = site.site_id
        else:
            active_site = store.get_active_site()
            if req.home_lat is None and req.home_lon is None:
                airspace = _apply_safety_limits(active_site.airspace, limits)
                home = airspace.home
                site_id = active_site.site_id
            else:
                home = GeoPoint(
                    lat=req.home_lat if req.home_lat is not None else active_site.airspace.home.lat,
                    lon=req.home_lon if req.home_lon is not None else active_site.airspace.home.lon,
                )
                if (
                    abs(home.lat - active_site.airspace.home.lat) < 0.01
                    and abs(home.lon - active_site.airspace.home.lon) < 0.01
                ):
                    airspace = _apply_safety_limits(active_site.airspace, limits)
                    site_id = active_site.site_id
                else:
                    airspace = _default_site_airspace(home, limits)
                    site_id = active_site.site_id

        telemetry = TelemetryState(
            position=home,
            alt_m=0.0,
            battery_pct=req.battery_pct,
            wind_mps=req.wind_mps,
            gps_fix=True,
            link_ok=True,
        )
        mission_id = req.mission_id or f"api-{uuid.uuid4().hex[:8]}"
        plan, tool_events = _get_planner().plan_mission(
            mission_id=mission_id,
            instruction=req.instruction,
            home=home,
        )
        safety = evaluate_safety(plan, telemetry, airspace)
        store.append_audit(
            "PLAN_CHECKED",
            mission_id=mission_id,
            actor="planner",
            detail={"site_id": site_id, "risk_level": safety.risk_level},
        )
        return {
            "mission_id": mission_id,
            "site_id": site_id,
            "planner_tools": tool_events,
            "plan": plan.model_dump(),
            "safety": safety.model_dump(),
        }

    @app.get("/missions", dependencies=[Depends(require_api_key)])
    def list_missions(
        limit: int = Query(default=50, ge=1, le=200),
        site_id: str | None = Query(default=None),
    ) -> list[dict[str, Any]]:
        persisted = {m["mission_id"]: m for m in store.list_missions(limit=limit, site_id=site_id)}
        with missions_lock:
            for rec in missions.values():
                if site_id and rec.site_id != site_id:
                    continue
                persisted[rec.mission_id] = _serialize_mission(rec)
        ordered = sorted(persisted.values(), key=lambda m: str(m.get("created_at", "")), reverse=True)
        return ordered[:limit]

    @app.post(
        "/missions",
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(require_api_key)],
    )
    def start_mission(req: StartMissionRequest) -> dict[str, Any]:
        if req.site_id is not None:
            site = store.get_site(req.site_id)
            if site is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Site '{req.site_id}' not found.",
                )
        else:
            site = store.get_active_site()

        mission_id = req.mission_id or f"msn-{uuid.uuid4().hex[:8]}"
        image_path = _decode_upload(mission_id, req.image_base64) if req.image_base64 is not None else ""
        now = _utc_now_iso()
        with missions_lock:
            if mission_id in missions:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Mission '{mission_id}' already exists.",
                )
            rec = _MissionRecord(
                mission_id=mission_id,
                site_id=site.site_id,
                instruction=req.instruction,
                status="PLANNING",
                created_at=now,
                updated_at=now,
                image_path=image_path,
                min_battery_rth=req.min_battery_rth,
                sim_obstacle=req.sim_obstacle,
            )
            missions[mission_id] = rec
            serialized = _serialize_mission(rec)

        store.upsert_mission(serialized, site_id=site.site_id)
        store.append_audit(
            "MISSION_STARTED",
            mission_id=mission_id,
            actor="operator",
            detail={
                "site_id": site.site_id,
                "instruction": req.instruction,
                "sim_obstacle": req.sim_obstacle,
            },
        )
        worker = threading.Thread(
            target=_run_mission_worker,
            args=(mission_id,),
            name=f"skycrew-mission-{mission_id}",
            daemon=True,
        )
        worker.start()
        return {
            "mission_id": mission_id,
            "status": "PLANNING",
            "poll_url": f"/missions/{mission_id}",
        }

    @app.get("/missions/{mission_id}", dependencies=[Depends(require_api_key)])
    def get_mission_status(mission_id: str) -> dict[str, Any]:
        with missions_lock:
            rec = missions.get(mission_id)
            if rec is not None:
                return _serialize_mission(rec)
        persisted = store.get_mission(mission_id)
        if persisted is not None:
            return persisted
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Mission '{mission_id}' not found.",
        )

    @app.post(
        "/missions/{mission_id}/decision",
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(require_api_key)],
    )
    def decide_mission(mission_id: str, req: MissionDecisionRequest) -> dict[str, Any]:
        with missions_lock:
            rec = missions.get(mission_id)
            if rec is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Mission '{mission_id}' not found.",
                )
            if rec.status != "AWAITING_APPROVAL":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Mission '{mission_id}' is in status '{rec.status}', not 'AWAITING_APPROVAL'.",
                )
            next_status = "EXECUTING" if req.approved else "REJECTING"
            rec.human_approved = req.approved
            rec.status = next_status
            rec.updated_at = _utc_now_iso()
            serialized = _serialize_mission(rec)
            site_id = rec.site_id
        store.upsert_mission(serialized, site_id=site_id)
        store.append_audit(
            "MISSION_DECISION",
            mission_id=mission_id,
            actor="operator",
            detail={"approved": req.approved, "next_status": next_status},
        )
        worker = threading.Thread(
            target=_resume_mission_worker,
            args=(mission_id, req.approved),
            name=f"skycrew-resume-{mission_id}",
            daemon=True,
        )
        worker.start()
        return {
            "mission_id": mission_id,
            "status": next_status,
            "approved": req.approved,
            "poll_url": f"/missions/{mission_id}",
        }

    @app.get("/missions/{mission_id}/export/{fmt}", dependencies=[Depends(require_api_key)])
    def export_mission(mission_id: str, fmt: str) -> Any:
        with missions_lock:
            rec = missions.get(mission_id)
            mission_data = _serialize_mission(rec) if rec is not None else store.get_mission(mission_id)
        if mission_data is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Mission '{mission_id}' not found.",
            )
        site_id = str(mission_data.get("site_id") or "px4_sitl_yard")
        site = store.get_site(site_id) or store.get_active_site()
        norm_fmt = fmt.lower()
        if norm_fmt == "qgc":
            return export_qgc_plan(mission_data, site.airspace)
        if norm_fmt == "wpl":
            return PlainTextResponse(
                content=export_mavlink_waypoints(mission_data, site.airspace),
                media_type="text/plain; charset=utf-8",
            )
        if norm_fmt == "geojson":
            return export_geojson(site.airspace, mission_data)
        if norm_fmt == "ros2":
            return export_ros2_nav_path(mission_data, site.airspace)
        if norm_fmt in ("kmz", "wpml"):
            plan_dict = mission_data.get("plan") or {}
            waypoints = [Waypoint.model_validate(wp) for wp in (plan_dict.get("waypoints") or [])]
            mission_plan = MissionPlan(
                mission_id=str(
                    plan_dict.get("mission_id") or mission_data.get("mission_id") or mission_id
                ),
                instruction=str(
                    plan_dict.get("instruction") or mission_data.get("instruction") or ""
                ),
                waypoints=waypoints,
                sop_citations=list(plan_dict.get("sop_citations") or []),
                rationale=str(plan_dict.get("rationale") or ""),
            )
            kmz_bytes = export_dji_wpml_kmz(mission_plan, home=site.airspace.home)
            safe_filename = re.sub(r"[^A-Za-z0-9_-]", "_", mission_id) or "mission"
            return Response(
                content=kmz_bytes,
                media_type="application/vnd.google-earth.kmz",
                headers={"Content-Disposition": f'attachment; filename="{safe_filename}.kmz"'},
            )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported export format '{fmt}'. Expected qgc, wpl, geojson, ros2, kmz, or wpml.",
        )

    # ── Sites & Geofences ──────────────────────────────────────────────────

    @app.get("/sites", dependencies=[Depends(require_api_key)])
    def list_sites() -> list[dict[str, Any]]:
        return [s.model_dump() for s in store.list_sites()]

    @app.post("/sites", dependencies=[Depends(require_api_key)])
    def save_site(site: SitePreset) -> dict[str, Any]:
        saved = store.save_site(site)
        store.append_audit(
            "SITE_SAVED",
            actor="operator",
            detail={"site_id": saved.site_id, "name": saved.name},
        )
        return saved.model_dump()

    @app.post("/sites/{site_id}/activate", dependencies=[Depends(require_api_key)])
    def activate_site(site_id: str) -> dict[str, Any]:
        try:
            activated = store.activate_site(site_id)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        store.append_audit(
            "SITE_ACTIVATED",
            actor="operator",
            detail={"site_id": activated.site_id, "name": activated.name},
        )
        return activated.model_dump()

    @app.post("/sites/{site_id}/nfz", dependencies=[Depends(require_api_key)])
    def add_site_nfz(site_id: str, nfz: GeofencePolygon) -> dict[str, Any]:
        try:
            updated = store.add_nfz(site_id, nfz)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        store.append_audit(
            "NFZ_ADDED",
            actor="operator",
            detail={"site_id": site_id, "nfz_name": nfz.name},
        )
        return updated.model_dump()

    @app.delete("/sites/{site_id}/nfz/{nfz_name}", dependencies=[Depends(require_api_key)])
    def delete_site_nfz(site_id: str, nfz_name: str) -> dict[str, Any]:
        try:
            updated = store.remove_nfz(site_id, nfz_name)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        store.append_audit(
            "NFZ_REMOVED",
            actor="operator",
            detail={"site_id": site_id, "nfz_name": nfz_name},
        )
        return updated.model_dump()

    # ── Tamper-Evident Audit Ledger ────────────────────────────────────────

    @app.get("/audit/ledger", dependencies=[Depends(require_api_key)])
    def get_audit_ledger(limit: int = Query(default=100, ge=1, le=500)) -> list[dict[str, Any]]:
        return store.list_audit_ledger(limit=limit)

    @app.get("/audit/verify", dependencies=[Depends(require_api_key)])
    def verify_audit() -> dict[str, Any]:
        return store.verify_audit_chain()

    @app.get("/metrics", dependencies=[Depends(require_api_key)])
    def metrics() -> dict[str, Any]:
        return {
            "rss_mb": get_process_rss_mb(),
            **GLOBAL_COST_TRACKER.snapshot(),
        }

    return app
