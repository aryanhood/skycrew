"""Integration tests on skycrew/integration: 4D DAA envelope + RemoteAerialVlmClient."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from PIL import Image

from skycrew.agents.executor import execute_mission, make_simulated_obstacle_source
from skycrew.agents.perception import (
    PerceptionAgent,
    PerceptionError,
    RemoteAerialVlmClient,
)
from skycrew.config import SkyCrewConfigError, load_vision_config
from skycrew.models import GeoPoint, MissionPlan, SafetyDecision, TelemetryState, Waypoint


class _DaaFlightClient:
    def __init__(self, *, battery_pct: float = 85.0) -> None:
        self.address = "udpout://test:14580"
        self.home = GeoPoint(lat=47.3977, lon=8.5456)
        self.battery_pct = battery_pct
        self.alt_m = 0.0
        self.armed = False
        self.hold_calls = 0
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
        return (1, 1)

    def is_mission_finished(self) -> bool:
        return self.ticks >= 1

    def hold(self) -> None:
        self.hold_calls += 1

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


def test_load_vision_config_defaults_and_loud_errors() -> None:
    default_cfg = load_vision_config(env={}, load_dotenv_file=False)
    assert default_cfg.backend == "gemini"
    assert default_cfg.aerial_vlm_url is None

    with pytest.raises(SkyCrewConfigError, match="VISION_BACKEND"):
        load_vision_config(env={"VISION_BACKEND": "unknown"}, load_dotenv_file=False)

    with pytest.raises(SkyCrewConfigError, match="AERIAL_VLM_URL"):
        load_vision_config(env={"VISION_BACKEND": "aerial_vlm"}, load_dotenv_file=False)

    ok_cfg = load_vision_config(
        env={"VISION_BACKEND": "aerial_vlm", "AERIAL_VLM_URL": "http://127.0.0.1:8080/"},
        load_dotenv_file=False,
    )
    assert ok_cfg.backend == "aerial_vlm"
    assert ok_cfg.aerial_vlm_url == "http://127.0.0.1:8080"


def test_remote_aerial_vlm_client_strict_json_and_mock_server(tmp_path: Path) -> None:
    img_path = tmp_path / "frame.jpg"
    Image.new("RGB", (64, 64)).save(img_path)

    valid_payload = '{"people_count":4,"vehicle_count":2,"two_wheeler_count":1,"total_objects":7,"lighting":"bright"}'
    transport_ok = httpx.MockTransport(
        lambda request: httpx.Response(200, text=valid_payload)
        if request.url.path == "/v1/analyze"
        else httpx.Response(404)
    )
    remote = RemoteAerialVlmClient(
        "http://aerial-vlm.local",
        http_client=httpx.Client(transport=transport_ok),
    )
    agent = PerceptionAgent(vision_caller=remote)
    res = agent.inspect_image(img_path, save_memory=False)
    assert res.valid_json is True
    assert res.output is not None
    assert res.output.people_count == 4
    assert res.output.total_objects == 7

    # Malformed JSON from server must fail loudly with zero repair
    transport_bad = httpx.MockTransport(
        lambda _req: httpx.Response(200, text='```json\n{"people_count": 1}\n```')
    )
    remote_bad = RemoteAerialVlmClient(
        "http://aerial-vlm.local",
        http_client=httpx.Client(transport=transport_bad),
    )
    with pytest.raises(PerceptionError, match="invalid JSON"):
        remote_bad.inspect_bytes(b"fake-bytes")
