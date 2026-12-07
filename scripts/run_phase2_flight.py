"""Phase 2 live PX4 SITL verification runner: arm -> takeoff -> waypoints -> RTH -> land."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from skycrew.agents.executor import execute_mission, make_simulated_obstacle_source
from skycrew.agents.safety import evaluate_safety
from skycrew.config import load_executor_config
from skycrew.models import AirspaceConfig, GeofencePolygon, GeoPoint, MissionPlan, Waypoint
from skycrew.sim.mavsdk_client import MavsdkClient


def _offset_point(origin: GeoPoint, north_m: float, east_m: float) -> GeoPoint:
    lat_deg = origin.lat + (north_m / 6_371_000.0) * (180.0 / math.pi)
    lon_deg = origin.lon + (east_m / (6_371_000.0 * math.cos(math.radians(origin.lat)))) * (
        180.0 / math.pi
    )
    return GeoPoint(lat=round(lat_deg, 7), lon=round(lon_deg, 7))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SkyCrew Phase 2 PX4 SITL flight check.")
    parser.add_argument("--mission-id", default="phase2-px4-smoke")
    parser.add_argument(
        "--min-battery-rth",
        type=float,
        default=None,
        help="Override mid-flight RTH battery threshold (used to test threshold-triggered Auto-RTH).",
    )
    parser.add_argument(
        "--operator-abort-after-s",
        type=float,
        default=None,
        help="Simulate an operator mid-flight abort/reject N seconds after mission waypoint loop starts.",
    )
    parser.add_argument(
        "--sim-obstacle",
        action="store_true",
        help="Inject one scripted obstacle labelled 'simulated' into the 4D DAA loop.",
    )
    args = parser.parse_args()

    cfg = load_executor_config()
    rth_battery_floor = (
        args.min_battery_rth if args.min_battery_rth is not None else cfg.safety.min_battery_pct
    )
    print(f"[SkyCrew Phase 2] Connecting to PX4 SITL at {cfg.mavsdk_address} ...")
    client = MavsdkClient(cfg.mavsdk_address)
    try:
        client.connect(timeout_s=30.0, ready_timeout_s=45.0)
        home = client.get_home()
        preflight = client.read_telemetry()
        print(
            f"[SkyCrew Phase 2] Connected! home=({home.lat:.6f}, {home.lon:.6f}) "
            f"battery={preflight.battery_pct:.1f}% gps_fix={preflight.gps_fix}"
        )

        # Build a safe 500m x 500m geofence around PX4's live home position
        boundary = GeofencePolygon(
            name="PX4 SITL Yard",
            vertices=[
                _offset_point(home, -250.0, -250.0),
                _offset_point(home, -250.0, 250.0),
                _offset_point(home, 250.0, 250.0),
                _offset_point(home, 250.0, -250.0),
            ],
        )
        airspace = AirspaceConfig(
            site_name="PX4 SITL",
            home=home,
            boundary=boundary,
            no_fly_zones=[],
            max_alt_m=cfg.safety.max_altitude_m,
            high_risk_alt_m=cfg.safety.high_risk_altitude_m,
            min_battery_pct=cfg.safety.min_battery_pct,
            high_risk_battery_pct=cfg.safety.high_risk_battery_pct,
            max_wind_mps=cfg.safety.max_wind_mps,
        )
        plan = MissionPlan(
            mission_id=args.mission_id,
            instruction="Fly 2-waypoint square around PX4 home at 15m and return home",
            waypoints=[
                Waypoint(
                    **_offset_point(home, 35.0, 0.0).model_dump(),
                    alt_m=15.0,
                    speed_mps=6.0,
                    action="INSPECT",
                ),
                Waypoint(
                    **_offset_point(home, 35.0, 35.0).model_dump(),
                    alt_m=15.0,
                    speed_mps=6.0,
                    action="INSPECT",
                ),
            ],
        )

        safety = evaluate_safety(plan, preflight, airspace)
        print(
            f"[SkyCrew Phase 2] Safety verdict: risk={safety.risk_level} "
            f"approved={safety.approved_to_fly} dist={safety.total_distance_m:.1f}m"
        )

        abort_started_at: float | None = None

        def _abort_signal() -> bool:
            nonlocal abort_started_at
            if args.operator_abort_after_s is None:
                return False
            if abort_started_at is None:
                abort_started_at = time.monotonic()
            return (time.monotonic() - abort_started_at) >= args.operator_abort_after_s

        log_dir = Path("data/flight_logs")
        log = execute_mission(
            client,
            plan,
            safety,
            abort_signal=_abort_signal if args.operator_abort_after_s is not None else None,
            airspace=airspace,
            obstacle_source=make_simulated_obstacle_source(home) if args.sim_obstacle else None,
            min_battery_rth_pct=rth_battery_floor,
            poll_interval_s=0.5,
            mission_timeout_s=180.0,
            rth_timeout_s=120.0,
            log_dir=log_dir,
        )
        print(f"[SkyCrew Phase 2] Flight finished: status={log.status} max_alt={log.max_alt_m}m")
        if log.rth_reason:
            print(f"[SkyCrew Phase 2] RTH reason: {log.rth_reason}")
        for ev in log.events:
            print(f"  - {ev.timestamp} | {ev.stage} | {ev.detail} | {ev.data}")
        print(f"[SkyCrew Phase 2] Saved JSON log: {log_dir / f'{plan.mission_id}.json'}")
        return 0 if log.status in ("COMPLETED", "AUTO_RTH_TRIGGERED") else 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
