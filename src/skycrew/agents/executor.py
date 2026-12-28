"""Executor Agent — flies approved missions via MAVSDK with Auto-RTH fallback."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from dynamic_envelope import (
    AirspaceConfig as DaaAirspaceConfig,
)
from dynamic_envelope import (
    DronePose,
    LandingPad,
    ObstacleTrack,
    compute_rejoin_leg,
    evaluate_envelope,
)
from dynamic_envelope import (
    GeoPoint as DaaGeoPoint,
)
from dynamic_envelope import (
    NoFlyZone as DaaNoFlyZone,
)
from pydantic import BaseModel, Field

from skycrew.agents.safety import evaluate_safety, haversine_m
from skycrew.models import (
    AirspaceConfig,
    GeoPoint,
    LatLon,
    MissionPlan,
    SafetyDecision,
    TelemetryState,
)
from skycrew.sim.mavsdk_client import FlightClient

_EARTH_RADIUS_M = 6_371_000.0
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_-]")
_GOTO_DAA_ACTIONS = frozenset(
    {
        "LATERAL_DETOUR_RIGHT",
        "LATERAL_DETOUR_LEFT",
        "VERTICAL_CLIMB",
        "ALTITUDE_STEP_DOWN",
        "DIVERT_ALTERNATE_PAD",
    }
)


def _sanitize_mission_id(mission_id: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", mission_id).lstrip("._-")
    return (cleaned or "mission")[:64]


def estimate_kinematics(
    prev_tel: TelemetryState | None,
    curr_tel: TelemetryState,
    dt_s: float,
    prev_heading_deg: float = 0.0,
) -> tuple[float, float, float, float]:
    """Estimate ENU velocity (vx=East, vy=North, vz=Up) in m/s and heading_deg from consecutive telemetry."""
    if prev_tel is None or dt_s < 1e-3:
        return 0.0, 0.0, 0.0, prev_heading_deg
    cos_lat = math.cos(math.radians(prev_tel.position.lat))
    east_m = math.radians(curr_tel.position.lon - prev_tel.position.lon) * cos_lat * _EARTH_RADIUS_M
    north_m = math.radians(curr_tel.position.lat - prev_tel.position.lat) * _EARTH_RADIUS_M
    up_m = curr_tel.alt_m - prev_tel.alt_m
    vx = east_m / dt_s
    vy = north_m / dt_s
    vz = up_m / dt_s
    horiz_speed = math.hypot(vx, vy)
    heading_deg = (
        math.degrees(math.atan2(vx, vy)) % 360.0 if horiz_speed > 0.25 else prev_heading_deg
    )
    return round(vx, 3), round(vy, 3), round(vz, 3), round(heading_deg, 2)


def _to_daa_airspace(
    home: GeoPoint,
    airspace: AirspaceConfig | None,
    min_battery_rth_pct: float,
) -> DaaAirspaceConfig:
    if airspace is None:
        cos_lat = max(1e-6, math.cos(math.radians(home.lat)))
        d_lat = 250.0 / 111_111.0
        d_lon = 250.0 / (111_111.0 * cos_lat)
        perimeter = [
            DaaGeoPoint(lat=home.lat - d_lat, lon=home.lon - d_lon),
            DaaGeoPoint(lat=home.lat - d_lat, lon=home.lon + d_lon),
            DaaGeoPoint(lat=home.lat + d_lat, lon=home.lon + d_lon),
            DaaGeoPoint(lat=home.lat + d_lat, lon=home.lon - d_lon),
        ]
        return DaaAirspaceConfig(
            origin=DaaGeoPoint(lat=home.lat, lon=home.lon),
            perimeter=perimeter,
            no_fly_zones=[],
            max_altitude_m=120.0,
            reserve_battery_pct=max(5.0, min(90.0, min_battery_rth_pct)),
        )
    return DaaAirspaceConfig(
        origin=DaaGeoPoint(lat=airspace.home.lat, lon=airspace.home.lon),
        perimeter=[DaaGeoPoint(lat=p.lat, lon=p.lon) for p in airspace.boundary.vertices],
        no_fly_zones=[
            DaaNoFlyZone(
                nfz_id=f"nfz_{idx}",
                name=nfz.name,
                polygon=[DaaGeoPoint(lat=v.lat, lon=v.lon) for v in nfz.vertices],
            )
            for idx, nfz in enumerate(airspace.no_fly_zones)
        ],
        max_altitude_m=airspace.max_alt_m,
        reserve_battery_pct=max(5.0, min(90.0, min_battery_rth_pct)),
    )


def make_simulated_obstacle_source(
    home: GeoPoint,
) -> Callable[[TelemetryState], list[ObstacleTrack]]:
    """Return a scripted converging obstacle source labelled 'simulated' for --sim-obstacle runs."""

    def _source(tel: TelemetryState) -> list[ObstacleTrack]:
        ref_lat = tel.position.lat if tel.position else home.lat
        ref_lon = tel.position.lon if tel.position else home.lon
        return [
            ObstacleTrack(
                track_id="sim-obs-1",
                label="simulated",
                category="uav",
                sensor_sources=["lidar_3d", "mmwave_radar"],
                lat=ref_lat + 0.00012,
                lon=ref_lon,
                alt_m=max(5.0, tel.alt_m),
                vx_mps=0.0,
                vy_mps=-5.0,
                vz_mps=0.0,
                radius_m=5.0,
            )
        ]

    return _source


def estimate_mission_timeout_s(
    plan: MissionPlan,
    home: LatLon,
    cruise_speed_mps: float = 5.0,
    min_timeout_s: float = 120.0,
    *,
    landing_target: LatLon | None = None,
) -> float:
    """Estimate a realistic mission watchdog timeout (seconds) from route geometry and speed."""
    effective_speed = max(0.5, float(cruise_speed_mps))
    if not plan.waypoints:
        return max(min_timeout_s, 120.0)
    end_point = landing_target if landing_target is not None else home
    path: list[LatLon] = [home, *plan.waypoints, end_point]
    total_distance_m = sum(haversine_m(path[i], path[i + 1]) for i in range(len(path) - 1))
    transit_s = total_distance_m / effective_speed
    waypoint_overhead_s = len(plan.waypoints) * 8.0
    takeoff_and_buffer_s = 45.0
    estimated_s = (transit_s + waypoint_overhead_s) * 1.5 + takeoff_and_buffer_s
    return round(max(float(min_timeout_s), estimated_s), 1)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class FlightEvent(BaseModel):
    """Single timestamped event in the flight execution log."""

    timestamp: str
    stage: str
    detail: str
    data: dict[str, Any] = Field(default_factory=dict)


class FlightLog(BaseModel):
    """Persistent flight log capturing arm, takeoff, waypoints, RTH, and landing."""

    mission_id: str
    mavsdk_address: str
    status: Literal[
        "COMPLETED",
        "AUTO_RTH_TRIGGERED",
        "ABORTED_SAFETY",
        "REJECTED_HITL",
        "FAILED",
    ]
    rth_reason: str | None = None
    started_at: str
    ended_at: str
    home: GeoPoint | None = None
    waypoints_count: int
    completed_waypoint_idx: int | None = None
    max_alt_m: float = 0.0
    start_battery_pct: float | None = None
    end_battery_pct: float | None = None
    events: list[FlightEvent] = Field(default_factory=list)
    telemetry_samples: list[TelemetryState] = Field(default_factory=list)


def _write_log(log: FlightLog, log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = log_dir.resolve()
    safe_id = _sanitize_mission_id(log.mission_id)
    out_path = (resolved_dir / f"{safe_id}.json").resolve()
    if out_path.parent != resolved_dir:
        raise ValueError(f"Refusing to write flight log outside {resolved_dir}: {out_path}")
    out_path.write_text(log.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def _wait_for_landing(
    client: FlightClient,
    events: list[FlightEvent],
    samples: list[TelemetryState],
    max_alt_m: float,
    timeout_s: float,
    poll_interval_s: float,
) -> tuple[bool, float, float | None]:
    deadline = time.monotonic() + timeout_s
    last_battery: float | None = samples[-1].battery_pct if samples else None
    last_tel: TelemetryState | None = None
    while time.monotonic() < deadline:
        tel = client.read_telemetry()
        last_tel = tel
        samples.append(tel)
        max_alt_m = max(max_alt_m, tel.alt_m)
        last_battery = tel.battery_pct
        state = client.landed_state()
        if state == "ON_GROUND" and not tel.armed:
            events.append(
                FlightEvent(
                    timestamp=_utc_now(),
                    stage="LANDED",
                    detail="Aircraft landed and disarmed",
                    data={
                        "alt_m": tel.alt_m,
                        "battery_pct": tel.battery_pct,
                        "armed": tel.armed,
                        "mode": client.flight_mode(),
                    },
                )
            )
            return True, max_alt_m, last_battery
        time.sleep(poll_interval_s)

    last_state = client.landed_state()
    if last_state == "ON_GROUND":
        events.append(
            FlightEvent(
                timestamp=_utc_now(),
                stage="LANDED_TIMEOUT_STILL_ARMED",
                detail=f"Aircraft on ground but still armed after {timeout_s:.1f}s",
                data={
                    "alt_m": last_tel.alt_m if last_tel else None,
                    "battery_pct": last_battery,
                    "armed": last_tel.armed if last_tel else True,
                },
            )
        )
    else:
        events.append(
            FlightEvent(
                timestamp=_utc_now(),
                stage="RTH_LANDING_TIMEOUT",
                detail=f"Did not confirm ON_GROUND + disarmed within {timeout_s:.1f}s",
                data={"last_landed_state": last_state},
            )
        )
    return False, max_alt_m, last_battery


def execute_mission(
    client: FlightClient,
    plan: MissionPlan,
    safety: SafetyDecision,
    *,
    human_approved: bool | None = None,
    abort_signal: Callable[[], bool] | None = None,
    airspace: AirspaceConfig | None = None,
    obstacle_source: Callable[[TelemetryState], list[ObstacleTrack]] | None = None,
    landing_target: LatLon | None = None,
    landing_pads: Sequence[LandingPad] | None = None,
    wind_from_deg: float | None = None,
    ambient_temp_c: float | None = None,
    capture_photos: bool = False,
    min_battery_rth_pct: float = 25.0,
    poll_interval_s: float = 0.5,
    mission_timeout_s: float | None = None,
    rth_timeout_s: float = 120.0,
    relay_acceptance_radius_m: float = 5.0,
    relay_timeout_s: float | None = None,
    log_dir: Path = Path("data/flight_logs"),
) -> FlightLog:
    """Execute an approved mission over MAVSDK with automatic Return-to-Launch fallback."""
    started_at = _utc_now()
    events: list[FlightEvent] = []
    samples: list[TelemetryState] = []

    if not safety.approved_to_fly:
        events.append(
            FlightEvent(
                timestamp=_utc_now(),
                stage="ABORTED_SAFETY",
                detail="Mission blocked by deterministic Safety Agent; aircraft never armed",
                data={"blocking_reasons": safety.blocking_reasons},
            )
        )
        log = FlightLog(
            mission_id=plan.mission_id,
            mavsdk_address=client.address,
            status="ABORTED_SAFETY",
            started_at=started_at,
            ended_at=_utc_now(),
            waypoints_count=len(plan.waypoints),
            events=events,
        )
        _write_log(log, log_dir)
        return log

    if safety.requires_human_approval and human_approved is not True:
        events.append(
            FlightEvent(
                timestamp=_utc_now(),
                stage="REJECTED_HITL",
                detail="High-risk mission lacked human operator approval; aircraft never armed",
                data={"high_risk_reasons": safety.high_risk_reasons},
            )
        )
        log = FlightLog(
            mission_id=plan.mission_id,
            mavsdk_address=client.address,
            status="REJECTED_HITL",
            rth_reason="Operator did not approve high-risk mission",
            started_at=started_at,
            ended_at=_utc_now(),
            waypoints_count=len(plan.waypoints),
            events=events,
        )
        _write_log(log, log_dir)
        return log

    home: GeoPoint | None = None
    start_battery: float | None = None
    end_battery: float | None = None
    max_alt_m = 0.0
    rth_reason: str | None = None
    completed_waypoint_idx: int | None = None

    try:
        home = client.get_home()
        preflight = client.read_telemetry()
        samples.append(preflight)
        start_battery = preflight.battery_pct
        max_alt_m = max(max_alt_m, preflight.alt_m)
        events.append(
            FlightEvent(
                timestamp=_utc_now(),
                stage="PREFLIGHT_TELEMETRY",
                detail="Connected to PX4 SITL and verified home/telemetry",
                data={"home": home.model_dump(), "battery_pct": preflight.battery_pct},
            )
        )

        # Fresh pre-arm safety re-check (catches battery/wind/GPS/link degradation during HITL wait)
        if airspace is not None:
            fresh_decision = evaluate_safety(
                plan,
                preflight,
                airspace,
                landing_target=landing_target,
            )
            if not fresh_decision.approved_to_fly:
                events.append(
                    FlightEvent(
                        timestamp=_utc_now(),
                        stage="ABORTED_SAFETY",
                        detail="Fresh pre-arm telemetry failed deterministic Safety re-check; aircraft never armed",
                        data={"blocking_reasons": fresh_decision.blocking_reasons},
                    )
                )
                log = FlightLog(
                    mission_id=plan.mission_id,
                    mavsdk_address=client.address,
                    status="ABORTED_SAFETY",
                    rth_reason="; ".join(fresh_decision.blocking_reasons),
                    started_at=started_at,
                    ended_at=_utc_now(),
                    home=home,
                    waypoints_count=len(plan.waypoints),
                    max_alt_m=round(max_alt_m, 2),
                    start_battery_pct=start_battery,
                    end_battery_pct=preflight.battery_pct,
                    events=events,
                    telemetry_samples=samples,
                )
                _write_log(log, log_dir)
                return log

        # 1. Arm
        client.arm()
        events.append(
            FlightEvent(
                timestamp=_utc_now(),
                stage="ARMED",
                detail="Motors armed via MAVSDK",
            )
        )

        # 2. Takeoff
        takeoff_alt = min(plan.waypoints[0].alt_m, 15.0)
        client.takeoff(takeoff_alt)
        after_takeoff = client.read_telemetry()
        samples.append(after_takeoff)
        max_alt_m = max(max_alt_m, after_takeoff.alt_m)
        events.append(
            FlightEvent(
                timestamp=_utc_now(),
                stage="TAKEOFF_COMPLETE",
                detail=f"Reached takeoff altitude {after_takeoff.alt_m:.1f}m",
                data={"alt_m": after_takeoff.alt_m, "target_alt_m": takeoff_alt},
            )
        )

        # 3. Upload & start mission
        if capture_photos:
            client.upload_and_start_mission(plan.waypoints, capture_photos=True)
        else:
            client.upload_and_start_mission(plan.waypoints)
        events.append(
            FlightEvent(
                timestamp=_utc_now(),
                stage="MISSION_STARTED",
                detail=f"Uploaded and started {len(plan.waypoints)}-waypoint mission",
                data={
                    "waypoints_count": len(plan.waypoints),
                    "capture_photos": capture_photos,
                },
            )
        )

        # 4. Monitor waypoints & watchdog Auto-RTH / 4D DAA conditions
        effective_timeout_s = (
            float(mission_timeout_s)
            if mission_timeout_s is not None
            else estimate_mission_timeout_s(
                plan,
                home,
                cruise_speed_mps=plan.waypoints[0].speed_mps if plan.waypoints else 5.0,
                landing_target=landing_target,
            )
        )
        daa_airspace = _to_daa_airspace(home, airspace, min_battery_rth_pct)
        daa_active = False
        last_daa_status = "CLEAR"
        last_daa_action = "NONE"
        resolved_pads = tuple(landing_pads) if landing_pads else ()
        last_wp = -1
        prev_tel: TelemetryState | None = None
        prev_ts: float | None = None
        heading_deg = 0.0
        deadline = time.monotonic() + effective_timeout_s
        while time.monotonic() < deadline:
            tel = client.read_telemetry()
            now_ts = time.monotonic()
            samples.append(tel)
            max_alt_m = max(max_alt_m, tel.alt_m)
            end_battery = tel.battery_pct

            dt_s = (now_ts - prev_ts) if prev_ts is not None else 0.0
            vx_mps, vy_mps, vz_mps, heading_deg = estimate_kinematics(
                prev_tel, tel, dt_s, prev_heading_deg=heading_deg
            )
            prev_tel = tel
            prev_ts = now_ts

            if abort_signal is not None and abort_signal():
                rth_reason = "Operator aborted/rejected mission mid-flight"
                break
            if not tel.link_ok:
                rth_reason = "Telemetry link lost mid-flight"
                break
            if tel.battery_pct < min_battery_rth_pct:
                rth_reason = f"Battery dropped to {tel.battery_pct:.1f}% (< {min_battery_rth_pct:.1f}% RTH floor)"
                break

            tracks = obstacle_source(tel) if obstacle_source is not None else []
            pose = DronePose(
                lat=tel.position.lat,
                lon=tel.position.lon,
                alt_m=max(0.0, tel.alt_m),
                heading_deg=heading_deg,
                vx_mps=vx_mps,
                vy_mps=vy_mps,
                vz_mps=vz_mps,
                battery_pct=tel.battery_pct,
            )
            env = evaluate_envelope(
                daa_airspace,
                pose,
                tracks,
                landing_pads=resolved_pads,
                wind_mps=tel.wind_mps,
                wind_from_deg=wind_from_deg,
                ambient_temp_c=ambient_temp_c,
            )
            if env.status == "AVOIDING":
                labels = [t.label for t in env.tracks]
                action = env.avoidance.action
                if last_daa_status != "AVOIDING" or last_daa_action != action:
                    events.append(
                        FlightEvent(
                            timestamp=_utc_now(),
                            stage="DAA_AVOIDING",
                            detail=f"DAA avoiding {labels}: {env.avoidance.reason}",
                            data={
                                "action": action,
                                "deconfliction_mode": env.avoidance.deconfliction_mode,
                                "geofence_safe": env.avoidance.geofence_safe,
                                "battery_safe": env.avoidance.battery_safe,
                                "obstacles": labels,
                            },
                        )
                    )
                if env.avoidance.geofence_safe and env.avoidance.battery_safe:
                    has_target = (
                        env.avoidance.target_lat is not None
                        and env.avoidance.target_lon is not None
                        and env.avoidance.target_alt_m is not None
                    )
                    if action in _GOTO_DAA_ACTIONS and has_target:
                        if not daa_active or last_daa_action != action:
                            goto_fn = getattr(client, "goto_location", None)
                            if goto_fn is None:
                                events.append(
                                    FlightEvent(
                                        timestamp=_utc_now(),
                                        stage="DAA_MANEUVER_FAILED",
                                        detail=f"Flight client does not implement goto_location() for {action}",
                                        data={"action": action, "obstacles": labels},
                                    )
                                )
                                rth_reason = (
                                    f"DAA maneuver {action} unavailable for {labels}: "
                                    "client lacks goto_location()"
                                )
                                break
                            assert env.avoidance.target_lat is not None
                            assert env.avoidance.target_lon is not None
                            assert env.avoidance.target_alt_m is not None
                            try:
                                goto_fn(
                                    env.avoidance.target_lat,
                                    env.avoidance.target_lon,
                                    env.avoidance.target_alt_m,
                                )
                            except Exception as goto_exc:
                                events.append(
                                    FlightEvent(
                                        timestamp=_utc_now(),
                                        stage="DAA_MANEUVER_FAILED",
                                        detail=f"goto_location() failed for {action}: {goto_exc}",
                                        data={
                                            "action": action,
                                            "obstacles": labels,
                                            "error": str(goto_exc),
                                        },
                                    )
                                )
                                rth_reason = (
                                    f"DAA maneuver {action} failed for {labels}: {goto_exc}"
                                )
                                break
                            daa_active = True
                            last_daa_status = env.status
                            last_daa_action = action
                            events.append(
                                FlightEvent(
                                    timestamp=_utc_now(),
                                    stage="DAA_MANEUVER",
                                    detail=f"Commanded {action} to ({env.avoidance.target_lat:.6f}, {env.avoidance.target_lon:.6f}, {env.avoidance.target_alt_m:.1f}m)",
                                    data={
                                        "action": action,
                                        "deconfliction_mode": env.avoidance.deconfliction_mode,
                                        "target_lat": env.avoidance.target_lat,
                                        "target_lon": env.avoidance.target_lon,
                                        "target_alt_m": env.avoidance.target_alt_m,
                                        "obstacles": labels,
                                    },
                                )
                            )
                    else:
                        if not daa_active or last_daa_action != action:
                            hold_fn = getattr(client, "hold", None)
                            if hold_fn is None:
                                events.append(
                                    FlightEvent(
                                        timestamp=_utc_now(),
                                        stage="DAA_HOLD_FAILED",
                                        detail=f"Flight client does not implement hold() for {labels}",
                                        data={"obstacles": labels},
                                    )
                                )
                                rth_reason = (
                                    f"DAA hold unavailable for {labels}: client lacks hold()"
                                )
                                break
                            try:
                                hold_fn()
                            except Exception as hold_exc:
                                events.append(
                                    FlightEvent(
                                        timestamp=_utc_now(),
                                        stage="DAA_HOLD_FAILED",
                                        detail=f"hold() failed for {labels}: {hold_exc}",
                                        data={"obstacles": labels, "error": str(hold_exc)},
                                    )
                                )
                                rth_reason = f"DAA hold failed for {labels}: {hold_exc}"
                                break
                            daa_active = True
                            last_daa_status = env.status
                            last_daa_action = action
                            events.append(
                                FlightEvent(
                                    timestamp=_utc_now(),
                                    stage="DAA_HOLD",
                                    detail=f"Commanded hold for obstacle(s) {labels}",
                                    data={"action": action, "obstacles": labels},
                                )
                            )
                else:
                    rth_reason = f"DAA unsafe avoidance for {labels}: {env.avoidance.reason}"
                    break
            else:
                if daa_active:
                    # Verify geofence-safe rejoin leg before resuming autonomous mission
                    next_wp_idx = (
                        (completed_waypoint_idx + 1) if completed_waypoint_idx is not None else 0
                    )
                    if plan.waypoints:
                        if next_wp_idx < len(plan.waypoints):
                            rejoin_wp = plan.waypoints[next_wp_idx]
                            rejoin_target = DaaGeoPoint(lat=rejoin_wp.lat, lon=rejoin_wp.lon)
                            rejoin_alt = rejoin_wp.alt_m
                        else:
                            end_pt = landing_target or home
                            rejoin_target = DaaGeoPoint(lat=end_pt.lat, lon=end_pt.lon)
                            rejoin_alt = max(0.0, tel.alt_m)
                        rejoin_ok = compute_rejoin_leg(
                            daa_airspace,
                            DaaGeoPoint(lat=tel.position.lat, lon=tel.position.lon),
                            max(0.0, tel.alt_m),
                            rejoin_target,
                            rejoin_alt,
                        )
                        if not rejoin_ok:
                            events.append(
                                FlightEvent(
                                    timestamp=_utc_now(),
                                    stage="DAA_REJOIN_UNSAFE",
                                    detail=(
                                        f"Rejoin leg to waypoint {next_wp_idx} violates geofence/NFZ; "
                                        "aborting to Auto-RTH"
                                    ),
                                    data={
                                        "next_waypoint_idx": next_wp_idx,
                                        "lat": tel.position.lat,
                                        "lon": tel.position.lon,
                                        "alt_m": tel.alt_m,
                                    },
                                )
                            )
                            rth_reason = (
                                f"DAA rejoin leg to waypoint {next_wp_idx} is not geofence-safe"
                            )
                            break

                    start_fn = getattr(client, "start_mission", None)
                    if start_fn is None:
                        events.append(
                            FlightEvent(
                                timestamp=_utc_now(),
                                stage="DAA_RESUME_FAILED",
                                detail="Flight client does not implement start_mission() to resume after DAA",
                            )
                        )
                        rth_reason = "DAA resume unavailable: client lacks start_mission()"
                        break
                    try:
                        start_fn()
                    except Exception as resume_exc:
                        events.append(
                            FlightEvent(
                                timestamp=_utc_now(),
                                stage="DAA_RESUME_FAILED",
                                detail=f"start_mission() failed on DAA resume: {resume_exc}",
                                data={"error": str(resume_exc)},
                            )
                        )
                        rth_reason = f"DAA resume failed: {resume_exc}"
                        break
                    daa_active = False
                    last_daa_action = "NONE"
                    last_daa_status = env.status
                    events.append(
                        FlightEvent(
                            timestamp=_utc_now(),
                            stage="DAA_RESUMED",
                            detail=f"Envelope {env.status}; resumed autonomous mission after DAA avoidance",
                            data={
                                "daa_status": env.status,
                                "lat": tel.position.lat,
                                "lon": tel.position.lon,
                                "alt_m": tel.alt_m,
                            },
                        )
                    )
                elif env.status != last_daa_status:
                    last_daa_status = env.status
                    if env.status == "TRACKING":
                        events.append(
                            FlightEvent(
                                timestamp=_utc_now(),
                                stage="DAA_TRACKING",
                                detail=f"Tracking {len(env.tracks)} obstacle(s) near safety envelope",
                                data={"obstacles": [t.label for t in env.tracks]},
                            )
                        )
                    elif env.status == "CLEAR":
                        events.append(
                            FlightEvent(
                                timestamp=_utc_now(),
                                stage="DAA_CLEAR",
                                detail="Safety envelope returned to CLEAR",
                            )
                        )

            current, total = client.mission_progress()
            if current > 0 and plan.waypoints:
                completed_waypoint_idx = min(current - 1, len(plan.waypoints) - 1)
            if current > last_wp:
                last_wp = current
                events.append(
                    FlightEvent(
                        timestamp=_utc_now(),
                        stage="WAYPOINT_PROGRESS",
                        detail=f"Mission progress {current}/{total}",
                        data={
                            "current": current,
                            "total": total,
                            "completed_waypoint_idx": completed_waypoint_idx,
                            "lat": tel.position.lat,
                            "lon": tel.position.lon,
                            "alt_m": tel.alt_m,
                            "battery_pct": tel.battery_pct,
                        },
                    )
                )

            if client.is_mission_finished():
                if plan.waypoints:
                    completed_waypoint_idx = len(plan.waypoints) - 1
                events.append(
                    FlightEvent(
                        timestamp=_utc_now(),
                        stage="WAYPOINTS_COMPLETE",
                        detail=f"All {total} waypoints completed",
                        data={
                            "completed_waypoint_idx": completed_waypoint_idx,
                            "lat": tel.position.lat,
                            "lon": tel.position.lon,
                            "alt_m": tel.alt_m,
                        },
                    )
                )
                break

            time.sleep(poll_interval_s)
        else:
            rth_reason = f"Mission exceeded {effective_timeout_s:.1f}s timeout"

        # 5. Return to launch or dock-to-dock relay landing
        if rth_reason is not None:
            events.append(
                FlightEvent(
                    timestamp=_utc_now(),
                    stage="AUTO_RTH_TRIGGERED",
                    detail=f"Auto-RTH triggered: {rth_reason}",
                    data={
                        "reason": rth_reason,
                        "completed_waypoint_idx": completed_waypoint_idx,
                    },
                )
            )
            client.return_to_launch()
            landed, max_alt_m, end_battery = _wait_for_landing(
                client, events, samples, max_alt_m, rth_timeout_s, poll_interval_s
            )
            final_status: Literal[
                "COMPLETED",
                "AUTO_RTH_TRIGGERED",
                "ABORTED_SAFETY",
                "REJECTED_HITL",
                "FAILED",
            ] = "AUTO_RTH_TRIGGERED" if landed else "FAILED"
            final_reason = (
                rth_reason
                if landed
                else f"{rth_reason}; landing confirmation timed out after {rth_timeout_s:.1f}s"
            )
            log = FlightLog(
                mission_id=plan.mission_id,
                mavsdk_address=client.address,
                status=final_status,
                rth_reason=final_reason,
                started_at=started_at,
                ended_at=_utc_now(),
                home=home,
                waypoints_count=len(plan.waypoints),
                completed_waypoint_idx=completed_waypoint_idx,
                max_alt_m=round(max_alt_m, 2),
                start_battery_pct=start_battery,
                end_battery_pct=end_battery,
                events=events,
                telemetry_samples=samples,
            )
            _write_log(log, log_dir)
            return log

        relay_arrived = True
        if landing_target is not None and haversine_m(home, landing_target) > 5.0:
            relay_alt_m = plan.waypoints[-1].alt_m if plan.waypoints else 25.0
            client.goto_location(landing_target.lat, landing_target.lon, relay_alt_m)
            events.append(
                FlightEvent(
                    timestamp=_utc_now(),
                    stage="RELAY_LANDING_COMMANDED",
                    detail=(
                        f"Dock-to-dock relay commanded to ({landing_target.lat:.6f}, "
                        f"{landing_target.lon:.6f}) at {relay_alt_m:.1f}m AGL"
                    ),
                    data={
                        "landing_target": landing_target.model_dump(),
                        "alt_m": relay_alt_m,
                    },
                )
            )
            effective_relay_timeout_s = (
                float(relay_timeout_s) if relay_timeout_s is not None else float(rth_timeout_s)
            )
            relay_deadline = time.monotonic() + effective_relay_timeout_s
            relay_arrived = False
            while time.monotonic() < relay_deadline:
                tel = client.read_telemetry()
                samples.append(tel)
                max_alt_m = max(max_alt_m, tel.alt_m)
                end_battery = tel.battery_pct
                dist_m = haversine_m(tel.position, landing_target)
                if dist_m <= relay_acceptance_radius_m or (
                    client.landed_state() == "ON_GROUND" and not tel.armed
                ):
                    relay_arrived = True
                    events.append(
                        FlightEvent(
                            timestamp=_utc_now(),
                            stage="RELAY_ARRIVED",
                            detail=f"Arrived at relay landing target (distance {dist_m:.2f}m)",
                            data={
                                "distance_m": round(dist_m, 2),
                                "lat": tel.position.lat,
                                "lon": tel.position.lon,
                                "alt_m": tel.alt_m,
                            },
                        )
                    )
                    break
                time.sleep(poll_interval_s)

            if not relay_arrived:
                events.append(
                    FlightEvent(
                        timestamp=_utc_now(),
                        stage="RELAY_ARRIVAL_TIMEOUT",
                        detail=(
                            f"Did not reach relay landing target within "
                            f"{effective_relay_timeout_s:.1f}s; commanding land()"
                        ),
                        data={"landing_target": landing_target.model_dump()},
                    )
                )

            client.land()
            events.append(
                FlightEvent(
                    timestamp=_utc_now(),
                    stage="LAND_COMMANDED",
                    detail="Commanded vertical land() at dock-to-dock relay target",
                    data={"landing_target": landing_target.model_dump()},
                )
            )
        else:
            client.return_to_launch()
            events.append(
                FlightEvent(
                    timestamp=_utc_now(),
                    stage="RTH_COMMANDED",
                    detail="Return-to-Launch commanded after mission completion",
                )
            )

        landed, max_alt_m, end_battery = _wait_for_landing(
            client, events, samples, max_alt_m, rth_timeout_s, poll_interval_s
        )
        completion_status: Literal[
            "COMPLETED",
            "AUTO_RTH_TRIGGERED",
            "ABORTED_SAFETY",
            "REJECTED_HITL",
            "FAILED",
        ] = "COMPLETED" if (landed and relay_arrived) else "FAILED"
        completion_reason: str | None = None
        if not relay_arrived:
            completion_reason = "Dock-to-dock relay arrival timed out"
        elif not landed:
            completion_reason = f"Landing confirmation timed out after {rth_timeout_s:.1f}s"

        log = FlightLog(
            mission_id=plan.mission_id,
            mavsdk_address=client.address,
            status=completion_status,
            rth_reason=completion_reason,
            started_at=started_at,
            ended_at=_utc_now(),
            home=home,
            waypoints_count=len(plan.waypoints),
            completed_waypoint_idx=completed_waypoint_idx,
            max_alt_m=round(max_alt_m, 2),
            start_battery_pct=start_battery,
            end_battery_pct=end_battery,
            events=events,
            telemetry_samples=samples,
        )
        _write_log(log, log_dir)
        return log

    except Exception as exc:
        rth_reason = f"In-flight exception: {exc}"
        events.append(
            FlightEvent(
                timestamp=_utc_now(),
                stage="AUTO_RTH_TRIGGERED",
                detail=f"Exception triggered emergency Auto-RTH: {exc}",
                data={
                    "error": str(exc),
                    "completed_waypoint_idx": completed_waypoint_idx,
                },
            )
        )
        try:
            client.return_to_launch()
        except Exception as rth_exc:
            events.append(
                FlightEvent(
                    timestamp=_utc_now(),
                    stage="RTH_ERROR",
                    detail=f"return_to_launch() also failed: {rth_exc}",
                )
            )
        log = FlightLog(
            mission_id=plan.mission_id,
            mavsdk_address=client.address,
            status="FAILED",
            rth_reason=rth_reason,
            started_at=started_at,
            ended_at=_utc_now(),
            home=home,
            waypoints_count=len(plan.waypoints),
            completed_waypoint_idx=completed_waypoint_idx,
            max_alt_m=round(max_alt_m, 2),
            start_battery_pct=start_battery,
            end_battery_pct=end_battery,
            events=events,
            telemetry_samples=samples,
        )
        _write_log(log, log_dir)
        raise
