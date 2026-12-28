"""Integration tests for 4D DAA envelope (maneuvers, tracking resume, rejoin, kinematics) and AerialVLM /v1/triage."""

from __future__ import annotations

import io
import json
import math
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from dynamic_envelope import (
    AvoidanceDecision,
    EnvelopeState,
    LandingPad,
    ObstacleTrack,
)
from dynamic_envelope import (
    GeoPoint as DaaGeoPoint,
)
from PIL import Image
from pydantic import ValidationError

from skycrew.agents.executor import (
    FlightLog,
    _to_daa_airspace,
    _write_log,
    estimate_kinematics,
    execute_mission,
    make_simulated_obstacle_source,
)
from skycrew.agents.perception import (
    PerceptionAgent,
    PerceptionError,
    RemoteAerialVlmClient,
)
from skycrew.config import SkyCrewConfigError, load_vision_config
from skycrew.models import (
    AirspaceConfig,
    GeofencePolygon,
    GeoPoint,
    MissionPlan,
    SafetyDecision,
    TelemetryState,
    Waypoint,
)
from skycrew.telemetry_cost import GLOBAL_COST_TRACKER


class _DaaFlightClient:
    def __init__(
        self,
        *,
        battery_pct: float = 85.0,
        wind_mps: float = 3.0,
        finish_on_tick: int = 1,
        fail_hold: bool = False,
    ) -> None:
        self.address = "udpout://test:14580"
        self.home = GeoPoint(lat=47.3977, lon=8.5456)
        self.pos = self.home
        self.battery_pct = battery_pct
        self.wind_mps = wind_mps
        self.finish_on_tick = finish_on_tick
        self.fail_hold = fail_hold
        self.alt_m = 0.0
        self.armed = False
        self.hold_calls = 0
        self.goto_calls: list[tuple[float, float, float]] = []
        self.start_mission_calls = 0
        self.land_calls = 0
        self.rtl_calls = 0
        self.ticks = 0

    def connect(self, timeout_s: float = 30.0) -> None:
        return None

    def get_home(self) -> GeoPoint:
        return self.home

    def read_telemetry(self) -> TelemetryState:
        return TelemetryState(
            position=self.pos,
            alt_m=self.alt_m,
            battery_pct=self.battery_pct,
            wind_mps=self.wind_mps,
            gps_fix=True,
            link_ok=True,
            armed=self.armed,
        )

    def arm(self) -> None:
        self.armed = True

    def takeoff(self, alt_m: float, timeout_s: float = 45.0) -> None:
        self.alt_m = alt_m

    def upload_and_start_mission(
        self, waypoints: list[Waypoint], *, capture_photos: bool = False
    ) -> None:
        return None

    def mission_progress(self) -> tuple[int, int]:
        self.ticks += 1
        return (min(self.ticks, self.finish_on_tick), self.finish_on_tick)

    def is_mission_finished(self) -> bool:
        return self.ticks >= self.finish_on_tick

    def hold(self) -> None:
        if self.fail_hold:
            raise RuntimeError("PX4 rejected hold command")
        self.hold_calls += 1

    def goto_location(self, lat: float, lon: float, alt_m: float) -> None:
        self.goto_calls.append((lat, lon, alt_m))
        self.pos = GeoPoint(lat=lat, lon=lon)
        self.alt_m = alt_m

    def start_mission(self) -> None:
        self.start_mission_calls += 1

    def land(self) -> None:
        self.land_calls += 1
        self.alt_m = 0.0
        self.armed = False

    def return_to_launch(self) -> None:
        self.rtl_calls += 1
        self.alt_m = 0.0
        self.armed = False

    def landed_state(self) -> str:
        return "ON_GROUND" if not self.armed else "IN_AIR"

    def flight_mode(self) -> str:
        return "HOLD"

    def close(self) -> None:
        return None


def _approved_plan_and_safety(home: GeoPoint) -> tuple[MissionPlan, SafetyDecision]:
    plan = MissionPlan(
        mission_id="daa-test-1",
        instruction="Inspect yard",
        waypoints=[Waypoint(lat=home.lat + 0.0002, lon=home.lon, alt_m=30.0)],
    )
    safety = SafetyDecision(
        approved_to_fly=True,
        requires_human_approval=False,
        risk_level="LOW",
        total_distance_m=45.0,
    )
    return plan, safety


def test_daa_clear_completes_without_hold_or_auto_rth(tmp_path: Path) -> None:
    client = _DaaFlightClient(battery_pct=85.0)
    plan, safety = _approved_plan_and_safety(client.home)
    log = execute_mission(
        client,
        plan,
        safety,
        obstacle_source=lambda _tel: [],
        poll_interval_s=0.01,
        log_dir=tmp_path,
    )
    assert log.status == "COMPLETED"
    assert client.hold_calls == 0
    assert client.start_mission_calls == 0
    assert client.rtl_calls == 1
    assert all(e.stage != "DAA_AVOIDING" for e in log.events)


def test_daa_avoiding_safe_commands_hold_and_logs_simulated_label(tmp_path: Path) -> None:
    client = _DaaFlightClient(battery_pct=85.0)
    plan, safety = _approved_plan_and_safety(client.home)
    log = execute_mission(
        client,
        plan,
        safety,
        obstacle_source=make_simulated_obstacle_source(client.home),
        poll_interval_s=0.01,
        log_dir=tmp_path,
    )
    assert log.status == "COMPLETED"
    assert client.hold_calls == 1
    hold_events = [e for e in log.events if e.stage == "DAA_HOLD"]
    assert len(hold_events) == 1
    assert "simulated" in hold_events[0].data["obstacles"]


def test_daa_hold_and_resume_lifecycle_when_obstacle_clears(tmp_path: Path) -> None:
    """When obstacle appears then clears, executor holds, then calls start_mission() and logs DAA_RESUMED."""
    client = _DaaFlightClient(battery_pct=85.0, finish_on_tick=3)
    plan, safety = _approved_plan_and_safety(client.home)
    sim_src = make_simulated_obstacle_source(client.home)
    call_idx = 0

    def _transient_obstacle(tel: TelemetryState):
        nonlocal call_idx
        call_idx += 1
        # Tick 1: converging obstacle -> DAA_HOLD; Ticks 2-3: clear -> DAA_RESUMED
        return sim_src(tel) if call_idx == 1 else []

    log = execute_mission(
        client,
        plan,
        safety,
        obstacle_source=_transient_obstacle,
        poll_interval_s=0.01,
        log_dir=tmp_path,
    )
    assert log.status == "COMPLETED"
    assert client.hold_calls == 1
    assert client.start_mission_calls == 1
    stages = [e.stage for e in log.events]
    assert "DAA_HOLD" in stages
    assert "DAA_RESUMED" in stages
    assert stages.index("DAA_HOLD") < stages.index("DAA_RESUMED")


def test_daa_no_per_tick_spam_and_resumes_from_tracking_status(tmp_path: Path) -> None:
    """Repeated AVOIDING ticks emit DAA events once; transitioning AVOIDING -> TRACKING resumes without deadlock."""
    client = _DaaFlightClient(battery_pct=85.0, finish_on_tick=5)
    plan, safety = _approved_plan_and_safety(client.home)
    home = client.home

    tick = 0

    def _fake_eval(airspace, pose, tracks, **kwargs):
        nonlocal tick
        tick += 1
        if tick <= 3:
            return EnvelopeState(
                status="AVOIDING",
                tracks=[
                    ObstacleTrack(
                        track_id="trk-1",
                        label="intruder",
                        lat=home.lat + 0.0001,
                        lon=home.lon,
                        alt_m=15.0,
                    )
                ],
                avoidance=AvoidanceDecision(
                    action="HOLD_YIELD",
                    geofence_safe=True,
                    battery_safe=True,
                    reason="Holding for intruder",
                ),
            )
        # Transition to TRACKING (not CLEAR): must STILL resume mission!
        return EnvelopeState(
            status="TRACKING",
            tracks=[
                ObstacleTrack(
                    track_id="trk-1",
                    label="intruder",
                    lat=home.lat + 0.0005,
                    lon=home.lon,
                    alt_m=15.0,
                )
            ],
            avoidance=AvoidanceDecision(action="NONE", reason="Tracking non-colliding traffic"),
        )

    with patch("skycrew.agents.executor.evaluate_envelope", side_effect=_fake_eval):
        log = execute_mission(
            client,
            plan,
            safety,
            poll_interval_s=0.0,
            log_dir=tmp_path,
        )

    assert log.status == "COMPLETED"
    assert client.hold_calls == 1
    assert client.start_mission_calls == 1
    # Transition-only logging: 3 AVOIDING ticks -> only ONE DAA_AVOIDING & ONE DAA_HOLD
    assert sum(1 for e in log.events if e.stage == "DAA_AVOIDING") == 1
    assert sum(1 for e in log.events if e.stage == "DAA_HOLD") == 1
    resumed = [e for e in log.events if e.stage == "DAA_RESUMED"]
    assert len(resumed) == 1
    assert resumed[0].data["daa_status"] == "TRACKING"


@pytest.mark.parametrize(
    "action",
    [
        "LATERAL_DETOUR_RIGHT",
        "LATERAL_DETOUR_LEFT",
        "VERTICAL_CLIMB",
        "ALTITUDE_STEP_DOWN",
        "DIVERT_ALTERNATE_PAD",
    ],
)
def test_daa_4d_maneuvers_call_goto_location_and_pass_env_params(
    tmp_path: Path, action: str
) -> None:
    """All 4D DAA avoidance maneuvers call goto_location (reserving hold() for HOLD_YIELD) and pass wind/temp/pads."""
    client = _DaaFlightClient(battery_pct=85.0, wind_mps=7.5, finish_on_tick=2)
    plan, safety = _approved_plan_and_safety(client.home)
    target_lat = client.home.lat + 0.0001
    target_lon = client.home.lon + 0.00015
    target_alt = 45.0 if action == "VERTICAL_CLIMB" else 20.0
    pad = LandingPad(
        pad_id="ralp-1",
        name="North RALP",
        location=DaaGeoPoint(lat=target_lat, lon=target_lon),
    )

    seen_kwargs: list[dict[str, object]] = []
    call_count = 0

    def _fake_eval(airspace, pose, tracks, **kwargs):
        nonlocal call_count
        call_count += 1
        seen_kwargs.append(kwargs)
        if call_count == 1:
            return EnvelopeState(
                status="AVOIDING",
                tracks=[
                    ObstacleTrack(
                        track_id="trk-m",
                        label="heli",
                        category="helicopter",
                        lat=client.home.lat + 0.001,
                        lon=client.home.lon,
                        alt_m=60.0,
                    )
                ],
                avoidance=AvoidanceDecision(
                    action=action,  # type: ignore[arg-type]
                    deconfliction_mode="STRATEGIC",
                    target_lat=target_lat,
                    target_lon=target_lon,
                    target_alt_m=target_alt,
                    geofence_safe=True,
                    battery_safe=True,
                    reason=f"Executing {action}",
                ),
            )
        return EnvelopeState(status="CLEAR")

    with patch("skycrew.agents.executor.evaluate_envelope", side_effect=_fake_eval):
        log = execute_mission(
            client,
            plan,
            safety,
            landing_pads=[pad],
            wind_from_deg=210.0,
            ambient_temp_c=42.0,
            poll_interval_s=0.0,
            log_dir=tmp_path,
        )

    assert log.status == "COMPLETED"
    assert client.hold_calls == 0
    assert client.goto_calls == [(target_lat, target_lon, target_alt)]
    assert client.start_mission_calls == 1
    assert any(e.stage == "DAA_MANEUVER" and e.data["action"] == action for e in log.events)
    assert seen_kwargs[0]["wind_mps"] == 7.5
    assert seen_kwargs[0]["wind_from_deg"] == 210.0
    assert seen_kwargs[0]["ambient_temp_c"] == 42.0
    assert seen_kwargs[0]["landing_pads"] == (pad,)


def test_daa_unsafe_rejoin_leg_triggers_auto_rth_instead_of_resuming(tmp_path: Path) -> None:
    """If compute_rejoin_leg returns False after a detour, executor aborts to Auto-RTH instead of resuming."""
    client = _DaaFlightClient(battery_pct=85.0, finish_on_tick=3)
    plan, safety = _approved_plan_and_safety(client.home)
    call_count = 0

    def _fake_eval(airspace, pose, tracks, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return EnvelopeState(
                status="AVOIDING",
                tracks=[],
                avoidance=AvoidanceDecision(
                    action="LATERAL_DETOUR_RIGHT",
                    target_lat=client.home.lat,
                    target_lon=client.home.lon + 0.0002,
                    target_alt_m=20.0,
                    geofence_safe=True,
                    battery_safe=True,
                    reason="Lateral detour",
                ),
            )
        return EnvelopeState(status="CLEAR")

    with (
        patch("skycrew.agents.executor.evaluate_envelope", side_effect=_fake_eval),
        patch("skycrew.agents.executor.compute_rejoin_leg", return_value=False),
    ):
        log = execute_mission(
            client,
            plan,
            safety,
            poll_interval_s=0.0,
            log_dir=tmp_path,
        )

    assert log.status == "AUTO_RTH_TRIGGERED"
    assert client.start_mission_calls == 0
    assert client.rtl_calls == 1
    assert "DAA_REJOIN_UNSAFE" in [e.stage for e in log.events]


def test_daa_hold_failure_does_not_log_daa_hold_and_triggers_auto_rth(tmp_path: Path) -> None:
    client = _DaaFlightClient(battery_pct=85.0, fail_hold=True)
    plan, safety = _approved_plan_and_safety(client.home)
    log = execute_mission(
        client,
        plan,
        safety,
        obstacle_source=make_simulated_obstacle_source(client.home),
        poll_interval_s=0.01,
        log_dir=tmp_path,
    )
    assert log.status == "AUTO_RTH_TRIGGERED"
    assert log.rth_reason is not None and "DAA hold failed" in log.rth_reason
    stages = [e.stage for e in log.events]
    assert "DAA_HOLD" not in stages
    assert "DAA_HOLD_FAILED" in stages
    assert client.rtl_calls == 1


def test_daa_avoiding_unsafe_battery_triggers_auto_rth(tmp_path: Path) -> None:
    # 20.1% is above 20.0% RTH floor, but 20.1 - 0.15 < 20.0 makes dynamic-envelope mark battery_safe=False
    client = _DaaFlightClient(battery_pct=20.1)
    plan, safety = _approved_plan_and_safety(client.home)
    log = execute_mission(
        client,
        plan,
        safety,
        obstacle_source=make_simulated_obstacle_source(client.home),
        min_battery_rth_pct=20.0,
        poll_interval_s=0.01,
        log_dir=tmp_path,
    )
    assert log.status == "AUTO_RTH_TRIGGERED"
    assert log.rth_reason is not None and "DAA unsafe avoidance" in log.rth_reason
    assert client.hold_calls == 0
    assert client.rtl_calls == 1


def test_estimate_kinematics_enu_velocity_and_heading() -> None:
    earth_r = 6_371_000.0
    lat0, lon0 = 47.3977, 8.5456
    # Move 10m East, 10m North, +2m Up in 2.0s -> vx=5, vy=5, vz=1, heading=45 deg
    d_lat = math.degrees(10.0 / earth_r)
    d_lon = math.degrees(10.0 / (earth_r * math.cos(math.radians(lat0))))
    prev = TelemetryState(position=GeoPoint(lat=lat0, lon=lon0), alt_m=20.0, battery_pct=85.0)
    curr = TelemetryState(
        position=GeoPoint(lat=lat0 + d_lat, lon=lon0 + d_lon), alt_m=22.0, battery_pct=84.5
    )

    vx, vy, vz, hdg = estimate_kinematics(prev, curr, dt_s=2.0)
    assert vx == pytest.approx(5.0, abs=0.05)
    assert vy == pytest.approx(5.0, abs=0.05)
    assert vz == pytest.approx(1.0, abs=0.01)
    assert hdg == pytest.approx(45.0, abs=0.2)

    # First sample (prev=None) returns zero velocity and preserves previous heading
    assert estimate_kinematics(None, curr, dt_s=1.0, prev_heading_deg=123.0) == (
        0.0,
        0.0,
        0.0,
        123.0,
    )


def test_to_daa_airspace_cosine_scaling_and_exact_altitude() -> None:
    # At equator, cos(0)=1.0 so d_lon == d_lat == 250 / 111111
    eq = GeoPoint(lat=0.0, lon=10.0)
    daa_eq = _to_daa_airspace(eq, None, 25.0)
    lons_eq = [p.lon for p in daa_eq.perimeter]
    assert (max(lons_eq) - min(lons_eq)) == pytest.approx(500.0 / 111_111.0, rel=1e-4)

    # At 60 deg N, cos(60)=0.5 so d_lon is 2x d_lat
    high_lat = GeoPoint(lat=60.0, lon=10.0)
    daa_hi = _to_daa_airspace(high_lat, None, 25.0)
    lons_hi = [p.lon for p in daa_hi.perimeter]
    assert (max(lons_hi) - min(lons_hi)) == pytest.approx(2.0 * 500.0 / 111_111.0, rel=1e-4)

    # Exact max_altitude_m preserved (and <10m fails loudly instead of silently bumping to 10.0)
    airspace_45 = AirspaceConfig(
        site_name="Low Ceiling Site",
        home=eq,
        boundary=GeofencePolygon(
            name="Yard",
            vertices=[
                GeoPoint(lat=-0.002, lon=9.998),
                GeoPoint(lat=-0.002, lon=10.002),
                GeoPoint(lat=0.002, lon=10.002),
                GeoPoint(lat=0.002, lon=9.998),
            ],
        ),
        max_alt_m=45.0,
        high_risk_alt_m=30.0,
    )
    assert _to_daa_airspace(eq, airspace_45, 25.0).max_altitude_m == 45.0

    airspace_5 = airspace_45.model_copy(update={"max_alt_m": 5.0, "high_risk_alt_m": 4.0})
    with pytest.raises(ValidationError):
        _to_daa_airspace(eq, airspace_5, 25.0)


def test_write_log_sanitizes_mission_id_against_path_traversal(tmp_path: Path) -> None:
    log = FlightLog(
        mission_id="../../outside",
        mavsdk_address="udpout://test:14580",
        status="ABORTED_SAFETY",
        started_at="2026-12-21T00:00:00Z",
        ended_at="2026-12-21T00:00:01Z",
        waypoints_count=1,
    )
    out = _write_log(log, tmp_path / "logs")
    assert out.parent == (tmp_path / "logs").resolve()
    assert out.exists()


def test_load_vision_config_defaults_and_loud_errors() -> None:
    default_cfg = load_vision_config(env={}, load_dotenv_file=False)
    assert default_cfg.backend == "gemini"
    assert default_cfg.aerial_vlm_url is None
    assert default_cfg.aerial_vlm_api_key is None
    assert default_cfg.aerial_vlm_timeout_s == 60.0

    with pytest.raises(SkyCrewConfigError, match="VISION_BACKEND"):
        load_vision_config(env={"VISION_BACKEND": "unknown"}, load_dotenv_file=False)

    with pytest.raises(SkyCrewConfigError, match="AERIAL_VLM_URL"):
        load_vision_config(env={"VISION_BACKEND": "aerial_vlm"}, load_dotenv_file=False)

    ok_cfg = load_vision_config(
        env={
            "VISION_BACKEND": "aerial_vlm",
            "AERIAL_VLM_URL": "http://127.0.0.1:8001/",
            "AERIAL_VLM_API_KEY": "vlm-secret-key",
        },
        load_dotenv_file=False,
    )
    assert ok_cfg.backend == "aerial_vlm"
    assert ok_cfg.aerial_vlm_url == "http://127.0.0.1:8001"
    assert ok_cfg.aerial_vlm_api_key == "vlm-secret-key"


def _triage_payload(
    *,
    severity: str,
    operator_action: str,
    headline: str,
    people: int = 0,
    vehicles: int = 0,
    two_wheelers: int = 0,
    lighting: str = "bright",
) -> str:
    return json.dumps(
        {
            "severity": severity,
            "headline": headline,
            "operator_action": operator_action,
            "findings": [],
            "counts": {
                "people_count": people,
                "vehicle_count": vehicles,
                "two_wheeler_count": two_wheelers,
                "total_objects": people + vehicles + two_wheelers,
                "lighting": lighting,
            },
            "change_summary": None,
            "limitations_note": "Optical triage note.",
            "work_order": None,
            "work_orders": [],
        }
    )


def test_remote_aerial_vlm_client_triage_mapping_422_and_retries(tmp_path: Path) -> None:
    """Verify POST /v1/triage mapping (CLEAR/ADVISORY/CRITICAL), 422 -> valid_json=False, 401/413 errors, and 503/timeout retries."""
    img_path = tmp_path / "frame.jpg"
    Image.new("RGB", (64, 64)).save(img_path)

    captured_headers: list[str | None] = []
    captured_paths: list[str] = []
    responses = [
        httpx.Response(
            200,
            text=_triage_payload(
                severity="CLEAR",
                operator_action="LOG_ONLY",
                headline="No anomalies detected in restricted perimeter.",
            ),
        ),
        httpx.Response(
            200,
            text=_triage_payload(
                severity="ADVISORY",
                operator_action="VERIFY_FEED",
                headline="2 vehicles detected inside restricted perimeter.",
                vehicles=2,
            ),
        ),
        httpx.Response(
            200,
            text=_triage_payload(
                severity="CRITICAL",
                operator_action="DISPATCH_SECURITY",
                headline="Security dispatch recommended: 2 people detected.",
                people=2,
                lighting="darker",
            ),
        ),
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(request.headers.get("X-API-Key"))
        captured_paths.append(request.url.path)
        assert b"restricted_perimeter" in request.content
        return responses.pop(0)

    before_reqs = GLOBAL_COST_TRACKER.snapshot()["llm_requests"]
    remote = RemoteAerialVlmClient(
        "http://aerial-vlm.local",
        api_key="my-vlm-key",
        zone_type="restricted_perimeter",
        retry_delays_s=(0.0,),
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    agent = PerceptionAgent(vision_caller=remote)

    # 1. CLEAR / LOG_ONLY -> CONTINUE, anomaly_detected=False
    r_clear = agent.inspect_image(img_path, save_memory=False)
    assert r_clear.valid_json is True
    assert r_clear.output is not None
    assert r_clear.output.anomaly_detected is False
    assert r_clear.output.recommended_action == "CONTINUE"
    assert captured_paths == ["/v1/triage"]
    assert captured_headers == ["my-vlm-key"]

    # 2. ADVISORY / VERIFY_FEED -> INVESTIGATE, anomaly_detected=True
    r_adv = agent.inspect_image(img_path, save_memory=False)
    assert r_adv.valid_json is True
    assert r_adv.output is not None
    assert r_adv.output.anomaly_detected is True
    assert r_adv.output.recommended_action == "INVESTIGATE"

    # 3. CRITICAL / DISPATCH_SECURITY -> ALERT_OPERATOR, anomaly_detected=True
    r_crit = agent.inspect_image(img_path, save_memory=False)
    assert r_crit.valid_json is True
    assert r_crit.output is not None
    assert r_crit.output.people_count == 2
    assert r_crit.output.anomaly_detected is True
    assert r_crit.output.recommended_action == "ALERT_OPERATOR"

    after_reqs = GLOBAL_COST_TRACKER.snapshot()["llm_requests"]
    assert after_reqs >= before_reqs + 3

    # 4. HTTP 422 (malformed VLM JSON) returns cleanly -> valid_json=False (no crash!)
    remote_422 = RemoteAerialVlmClient(
        "http://aerial-vlm.local",
        retry_delays_s=(0.0,),
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(422, json={"detail": "ParseError: invalid JSON"})
            )
        ),
    )
    res_422 = PerceptionAgent(vision_caller=remote_422).inspect_image(img_path, save_memory=False)
    assert res_422.valid_json is False
    assert res_422.output is None
    assert res_422.validation_error is not None

    # 5. HTTP 401 and 413 raise PerceptionError immediately
    for err_code in (401, 413):
        remote_err = RemoteAerialVlmClient(
            "http://aerial-vlm.local",
            retry_delays_s=(0.0,),
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda _req, code=err_code: httpx.Response(code, json={"detail": "error"})
                )
            ),
        )
        with pytest.raises(PerceptionError, match=f"HTTP {err_code}"):
            remote_err.inspect_bytes(b"img-bytes")

    # 6. Transient HTTP 503 and TimeoutException retry with bounded backoff then succeed
    attempts = 0

    def _flaky_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("cold start")
        if attempts == 2:
            return httpx.Response(503, json={"detail": "busy"}, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            text=_triage_payload(
                severity="CLEAR", operator_action="LOG_ONLY", headline="Clear after retry."
            ),
        )

    remote_retry = RemoteAerialVlmClient(
        "http://aerial-vlm.local",
        retry_delays_s=(0.0, 0.0),
        http_client=httpx.Client(transport=httpx.MockTransport(_flaky_handler)),
    )
    res_retry = PerceptionAgent(vision_caller=remote_retry).inspect_image(
        img_path, save_memory=False
    )
    assert attempts == 3
    assert res_retry.valid_json is True
    assert res_retry.output is not None
    assert res_retry.output.recommended_action == "CONTINUE"


def test_remote_aerial_vlm_contract_against_real_aerial_vlm_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fast CPU contract test exercising RemoteAerialVlmClient directly against aerial_vlm.serve.create_app (200/401/413/422/503)."""
    peer_repo = Path(__file__).resolve().parents[3] / "aerial-vlm"
    if peer_repo.is_dir() and str(peer_repo) not in sys.path:
        sys.path.insert(0, str(peer_repo))

    aerial_serve = pytest.importorskip("aerial_vlm.serve")
    from aerial_vlm.schema import parse_output
    from fastapi.testclient import TestClient

    img_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 120, 120)).save(img_buf, format="JPEG")
    img_bytes = img_buf.getvalue()
    img_path = tmp_path / "contract.jpg"
    img_path.write_bytes(img_bytes)

    class _StubAnalyzer:
        def __init__(self, reply: str, delay_s: float = 0.0) -> None:
            self.reply = reply
            self.delay_s = delay_s

        def analyze(self, image):
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            return parse_output(self.reply), self.reply

    # 1. 200 CRITICAL (people_count >= 1 in restricted_perimeter -> ALERT_OPERATOR) + 401 unauthorized
    monkeypatch.setenv("AERIAL_VLM_API_KEY", "contract-key")
    monkeypatch.delenv("AERIAL_VLM_MAX_UPLOAD_MB", raising=False)
    app_ok = aerial_serve.create_app(
        analyzer=_StubAnalyzer(
            '{"people_count": 1, "vehicle_count": 0, "two_wheeler_count": 0, "total_objects": 1, "lighting": "bright"}'
        )
    )
    tc_ok = TestClient(app_ok)
    client_ok = RemoteAerialVlmClient(
        "http://testserver",
        api_key="contract-key",
        zone_type="restricted_perimeter",
        retry_delays_s=(0.0,),
        http_client=tc_ok,
    )
    res_ok = PerceptionAgent(vision_caller=client_ok).inspect_image(img_path, save_memory=False)
    assert res_ok.valid_json is True
    assert res_ok.output is not None
    assert res_ok.output.anomaly_detected is True
    assert res_ok.output.recommended_action == "ALERT_OPERATOR"

    # 401 wrong key
    client_unauth = RemoteAerialVlmClient(
        "http://testserver",
        api_key="wrong-key",
        retry_delays_s=(0.0,),
        http_client=tc_ok,
    )
    with pytest.raises(PerceptionError, match="HTTP 401"):
        client_unauth.inspect_bytes(img_bytes)

    # 2. 422 malformed VLM JSON -> valid_json=False without crashing
    app_422 = aerial_serve.create_app(analyzer=_StubAnalyzer("not valid json at all"))
    client_422 = RemoteAerialVlmClient(
        "http://testserver",
        api_key="contract-key",
        retry_delays_s=(0.0,),
        http_client=TestClient(app_422),
    )
    res_422 = PerceptionAgent(vision_caller=client_422).inspect_image(img_path, save_memory=False)
    assert res_422.valid_json is False
    assert res_422.output is None

    # 3. 413 payload too large
    monkeypatch.setenv("AERIAL_VLM_MAX_UPLOAD_MB", "0.0001")
    with pytest.raises(PerceptionError, match="HTTP 413"):
        client_ok.inspect_bytes(img_bytes)
    monkeypatch.delenv("AERIAL_VLM_MAX_UPLOAD_MB", raising=False)

    # 4. 503 busy concurrency gate (max_concurrency=1, timeout=0)
    app_busy = aerial_serve.create_app(
        analyzer=_StubAnalyzer(
            '{"people_count": 0, "vehicle_count": 0, "two_wheeler_count": 0, "total_objects": 0, "lighting": "bright"}',
            delay_s=0.35,
        ),
        max_concurrency=1,
        inference_timeout_seconds=0.0,
    )
    tc_busy = TestClient(app_busy)
    holder = threading.Thread(
        target=lambda: tc_busy.post(
            "/v1/triage",
            files={"file": ("f.jpg", img_bytes, "image/jpeg")},
            headers={"X-API-Key": "contract-key"},
        )
    )
    holder.start()
    time.sleep(0.05)
    try:
        client_busy = RemoteAerialVlmClient(
            "http://testserver",
            api_key="contract-key",
            retry_delays_s=(),
            http_client=tc_busy,
        )
        with pytest.raises(PerceptionError, match="HTTP 503"):
            client_busy.inspect_bytes(img_bytes)
    finally:
        holder.join(timeout=2.0)


def test_vlm_bench_runs_with_aerial_vlm_backend_without_gemini_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eval import vlm_bench

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (64, 64)).save(img_dir / "sample.jpg")
    manifest = {
        "license": "CC BY-NC-SA 3.0",
        "download_size_mb": 1.0,
        "resize_max_dim": 1024,
        "images_dir": str(img_dir),
        "images": [
            {
                "image_name": "sample.jpg",
                "slice": "bright_sparse",
                "brightness": 180.0,
                "ground_truth": {
                    "people": 2,
                    "vehicles": 1,
                    "two_wheelers": 0,
                    "total_objects": 3,
                },
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out_path = tmp_path / "out.json"
    ckpt_path = tmp_path / "ckpt.jsonl"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("VISION_BACKEND", "aerial_vlm")
    monkeypatch.setenv("AERIAL_VLM_URL", "http://aerial-vlm.local")

    # Mock httpx.Client used by RemoteAerialVlmClient so no network is touched
    payload = _triage_payload(
        severity="CRITICAL",
        operator_action="DISPATCH_SECURITY",
        headline="2 people and 1 vehicle detected.",
        people=2,
        vehicles=1,
        two_wheelers=0,
        lighting="bright",
    )
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, text=payload))
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: real_client(transport=transport),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "vlm_bench.py",
            "--manifest",
            str(manifest_path),
            "--checkpoint",
            str(ckpt_path),
            "--output",
            str(out_path),
            "--delay-s",
            "0",
        ],
    )

    rc = vlm_bench.main()
    assert rc == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["summary"]["overall"]["valid_json_count"] == 1
    assert "AerialVLM" in saved["summary"]["inference_location"]


def test_cli_mission_allows_optional_image(monkeypatch: pytest.MonkeyPatch) -> None:
    from skycrew import cli

    captured: dict[str, object] = {}

    def _fake_run(args):
        captured["instruction"] = args.instruction
        captured["image"] = args.image
        captured["sim_obstacle"] = args.sim_obstacle
        return 0

    monkeypatch.setattr(cli, "_run_mission_cmd", _fake_run)
    rc = cli.main(["mission", "Inspect north perimeter", "--sim-obstacle"])
    assert rc == 0
    assert captured == {
        "instruction": "Inspect north perimeter",
        "image": None,
        "sim_obstacle": True,
    }
