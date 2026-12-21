"""Integration tests for 4D DAA envelope (hold/resume, kinematics, airspace) and RemoteAerialVlmClient."""

from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import pytest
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
        finish_on_tick: int = 1,
        fail_hold: bool = False,
    ) -> None:
        self.address = "udpout://test:14580"
        self.home = GeoPoint(lat=47.3977, lon=8.5456)
        self.battery_pct = battery_pct
        self.finish_on_tick = finish_on_tick
        self.fail_hold = fail_hold
        self.alt_m = 0.0
        self.armed = False
        self.hold_calls = 0
        self.start_mission_calls = 0
        self.rtl_calls = 0
        self.ticks = 0

    def connect(self, timeout_s: float = 30.0) -> None:
        return None

    def get_home(self) -> GeoPoint:
        return self.home

    def read_telemetry(self) -> TelemetryState:
        return TelemetryState(
            position=self.home,
            alt_m=self.alt_m,
            battery_pct=self.battery_pct,
            wind_mps=3.0,
            gps_fix=True,
            link_ok=True,
            armed=self.armed,
        )

    def arm(self) -> None:
        self.armed = True

    def takeoff(self, alt_m: float, timeout_s: float = 45.0) -> None:
        self.alt_m = alt_m

    def upload_and_start_mission(self, waypoints: list[Waypoint]) -> None:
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

    def start_mission(self) -> None:
        self.start_mission_calls += 1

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
    assert estimate_kinematics(None, curr, dt_s=1.0, prev_heading_deg=123.0) == (0.0, 0.0, 0.0, 123.0)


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

    with pytest.raises(SkyCrewConfigError, match="VISION_BACKEND"):
        load_vision_config(env={"VISION_BACKEND": "unknown"}, load_dotenv_file=False)

    with pytest.raises(SkyCrewConfigError, match="AERIAL_VLM_URL"):
        load_vision_config(env={"VISION_BACKEND": "aerial_vlm"}, load_dotenv_file=False)

    ok_cfg = load_vision_config(
        env={
            "VISION_BACKEND": "aerial_vlm",
            "AERIAL_VLM_URL": "http://127.0.0.1:8080/",
            "AERIAL_VLM_API_KEY": "vlm-secret-key",
        },
        load_dotenv_file=False,
    )
    assert ok_cfg.backend == "aerial_vlm"
    assert ok_cfg.aerial_vlm_url == "http://127.0.0.1:8080"
    assert ok_cfg.aerial_vlm_api_key == "vlm-secret-key"


def test_remote_aerial_vlm_client_metadata_apikey_anomaly_cost_and_invalid_json(tmp_path: Path) -> None:
    img_path = tmp_path / "frame.jpg"
    Image.new("RGB", (64, 64)).save(img_path)

    captured_headers: list[str | None] = []
    # Includes extra server metadata fields that must be ignored cleanly
    normal_payload = json.dumps(
        {
            "people_count": 4,
            "vehicle_count": 2,
            "two_wheeler_count": 1,
            "total_objects": 7,
            "lighting": "bright",
            "model_version": "aerial-vlm-v2",
            "server_latency_ms": 42.3,
        }
    )
    crowded_payload = json.dumps(
        {
            "people_count": 25,
            "vehicle_count": 15,
            "two_wheeler_count": 5,
            "total_objects": 45,
            "lighting": "darker",
            "request_id": "req-99",
        }
    )
    responses = [normal_payload, crowded_payload]

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(request.headers.get("X-API-Key"))
        if request.url.path == "/v1/analyze":
            return httpx.Response(200, text=responses.pop(0))
        return httpx.Response(404)

    before_reqs = GLOBAL_COST_TRACKER.snapshot()["llm_requests"]
    remote = RemoteAerialVlmClient(
        "http://aerial-vlm.local",
        api_key="my-vlm-key",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    agent = PerceptionAgent(vision_caller=remote)

    # 1. Normal frame (<40 objects -> anomaly_detected=False, CONTINUE)
    res_normal = agent.inspect_image(img_path, save_memory=False)
    assert res_normal.valid_json is True
    assert res_normal.output is not None
    assert res_normal.output.total_objects == 7
    assert res_normal.output.anomaly_detected is False
    assert res_normal.output.recommended_action == "CONTINUE"
    assert captured_headers[0] == "my-vlm-key"

    # 2. Crowded frame (>=40 objects -> anomaly_detected=True, INSPECT_AND_HOLD)
    res_crowded = agent.inspect_image(img_path, save_memory=False)
    assert res_crowded.valid_json is True
    assert res_crowded.output is not None
    assert res_crowded.output.total_objects == 45
    assert res_crowded.output.anomaly_detected is True
    assert res_crowded.output.recommended_action == "INSPECT_AND_HOLD"

    # Global cost tracker recorded both remote VLM calls
    after_reqs = GLOBAL_COST_TRACKER.snapshot()["llm_requests"]
    assert after_reqs >= before_reqs + 2

    # 3. Malformed JSON returns raw text so PerceptionAgent records valid_json=False (zero repair)
    bad_text = '```json\n{"people_count": 1}\n```'
    transport_bad = httpx.MockTransport(lambda _req: httpx.Response(200, text=bad_text))
    remote_bad = RemoteAerialVlmClient(
        "http://aerial-vlm.local",
        http_client=httpx.Client(transport=transport_bad),
    )
    raw, in_tok, out_tok = remote_bad.inspect_bytes(b"fake-bytes")
    assert raw == bad_text
    assert in_tok is None and out_tok is None

    bad_agent = PerceptionAgent(vision_caller=remote_bad)
    res_bad = bad_agent.inspect_image(img_path, save_memory=False)
    assert res_bad.valid_json is False
    assert res_bad.output is None
    assert res_bad.validation_error is not None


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
                "ground_truth": {"people": 2, "vehicles": 1, "two_wheelers": 0, "total_objects": 3},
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
    payload = '{"people_count":2,"vehicle_count":1,"two_wheeler_count":0,"total_objects":3,"lighting":"bright"}'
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
