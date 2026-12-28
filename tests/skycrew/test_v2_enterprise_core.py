"""Unit and integration tests for SkyCrew V2 enterprise capabilities.

Covers:
- DJI WPML 1.0.2 `.kmz` exporter and FastAPI `/export/kmz` + `/export/wpml` routes
- Deterministic lawnmower thermal grid, corridor, and multi-battery leg planners
- Unified 5-site industrial presets including 2.4 km x 2.4 km Bhadla Solar Park
- Configurable Safety envelopes & dock-to-dock `landing_target` checks
- Executor dock-to-dock relay (`goto_location`), `estimate_mission_timeout_s`,
  `completed_waypoint_idx` checkpointing, and MAVSDK camera/wind/goto support
"""

from __future__ import annotations

import io
import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from mavsdk.plugins.mission import MissionItem
from mavsdk.plugins.telemetry import FixType

from skycrew.agents.executor import estimate_mission_timeout_s, execute_mission
from skycrew.agents.safety import evaluate_safety, haversine_m, point_in_polygon
from skycrew.api import create_app
from skycrew.exporters import export_dji_wpml_kmz
from skycrew.models import GeoPoint, LatLon, MissionPlan, SafetyDecision, TelemetryState, Waypoint
from skycrew.planning import (
    GridSurveyConfig,
    generate_corridor_mission,
    generate_grid_mission,
    split_mission_by_battery,
)
from skycrew.sim.mavsdk_client import MavsdkClient
from skycrew.sites import build_default_sites, get_site_preset, offset_point
from skycrew.storage import SkyCrewStore

_KML_NS = {"kml": "http://www.opengis.net/kml/2.2", "wpml": "http://www.dji.com/wpmz/1.0.2"}


# ── 1. DJI WPML .kmz Exporter & API ─────────────────────────────────────────


def test_export_dji_wpml_kmz_structure_and_xml_validity() -> None:
    home = LatLon(lat=27.5390, lon=71.9150)
    plan = MissionPlan(
        mission_id="msn-bhadla-wpml-01",
        instruction="Thermal grid inspection & anomaly check <Block B-04>",
        waypoints=[
            Waypoint(lat=27.5410, lon=71.9130, alt_m=25.0, speed_mps=5.0, action="INSPECT"),
            Waypoint(lat=27.5420, lon=71.9130, alt_m=25.0, speed_mps=5.0, action="INSPECT"),
            Waypoint(lat=27.5420, lon=71.9140, alt_m=25.0, speed_mps=4.5, action="INSPECT"),
        ],
    )

    kmz_bytes = export_dji_wpml_kmz(
        plan,
        home=home,
        cruise_speed_mps=5.0,
        gimbal_pitch_deg=-90.0,
        take_photo_at_waypoints=True,
    )
    assert isinstance(kmz_bytes, bytes)
    assert len(kmz_bytes) > 200

    with zipfile.ZipFile(io.BytesIO(kmz_bytes), mode="r") as zf:
        names = set(zf.namelist())
        assert names == {"wpmz/template.kml", "wpmz/waylines.wpml"}
        template_xml = zf.read("wpmz/template.kml").decode("utf-8")
        waylines_xml = zf.read("wpmz/waylines.wpml").decode("utf-8")

    # Both XML payloads must parse strictly with ElementTree
    template_root = ET.fromstring(template_xml)
    waylines_root = ET.fromstring(waylines_xml)

    assert template_root.find(".//wpml:missionConfig", _KML_NS) is not None
    assert waylines_root.find(".//wpml:missionConfig", _KML_NS) is not None

    height_mode = waylines_root.find(".//wpml:executeHeightMode", _KML_NS)
    assert height_mode is not None and height_mode.text == "relativeToStartPoint"

    placemarks = waylines_root.findall(".//kml:Folder/kml:Placemark", _KML_NS)
    assert len(placemarks) == 3

    speeds = [pm.findtext("wpml:waypointSpeed", namespaces=_KML_NS) for pm in placemarks]
    assert speeds == ["5.00", "5.00", "4.50"]

    pitches = [el.text for el in waylines_root.findall(".//wpml:gimbalPitchRotateAngle", _KML_NS)]
    assert pitches == ["-90.0", "-90.0", "-90.0"]

    funcs = [el.text for el in waylines_root.findall(".//wpml:actionActuatorFunc", _KML_NS)]
    assert funcs.count("gimbalRotate") == 3
    assert funcs.count("takePhoto") == 3

    # When take_photo_at_waypoints=False, no takePhoto actions should be emitted
    kmz_no_photo = export_dji_wpml_kmz(plan, take_photo_at_waypoints=False)
    with zipfile.ZipFile(io.BytesIO(kmz_no_photo), mode="r") as zf:
        no_photo_root = ET.fromstring(zf.read("wpmz/waylines.wpml").decode("utf-8"))
    no_photo_funcs = [
        el.text for el in no_photo_root.findall(".//wpml:actionActuatorFunc", _KML_NS)
    ]
    assert "takePhoto" not in no_photo_funcs
    assert no_photo_funcs.count("gimbalRotate") == 3


def test_api_export_kmz_and_wpml_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "kmz_api.db"
    app = create_app(api_key="v2-key", enable_tracing=False, db_path=db_file)
    client = TestClient(app)
    headers = {"X-API-Key": "v2-key"}

    store = SkyCrewStore(db_file)
    bhadla = store.get_site("bhadla_solar_rajasthan")
    assert bhadla is not None
    home = bhadla.airspace.home
    store.upsert_mission(
        {
            "mission_id": "msn-bhadla-kmz",
            "site_id": "bhadla_solar_rajasthan",
            "instruction": "Thermal grid over Block B-04",
            "status": "COMPLETED",
            "created_at": "2026-12-21T00:00:00+00:00",
            "updated_at": "2026-12-21T00:05:00+00:00",
            "plan": {
                "waypoints": [
                    {
                        "lat": home.lat + 0.001,
                        "lon": home.lon - 0.001,
                        "alt_m": 25.0,
                        "speed_mps": 5.0,
                        "action": "INSPECT",
                    },
                    {
                        "lat": home.lat + 0.002,
                        "lon": home.lon - 0.001,
                        "alt_m": 25.0,
                        "speed_mps": 5.0,
                        "action": "INSPECT",
                    },
                ]
            },
        },
        site_id="bhadla_solar_rajasthan",
    )
    store.close()

    for fmt in ("kmz", "wpml"):
        resp = client.get(f"/missions/msn-bhadla-kmz/export/{fmt}", headers=headers)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/vnd.google-earth.kmz")
        assert 'filename="msn-bhadla-kmz.kmz"' in resp.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(resp.content), mode="r") as zf:
            assert {"wpmz/template.kml", "wpmz/waylines.wpml"} <= set(zf.namelist())
            root = ET.fromstring(zf.read("wpmz/waylines.wpml").decode("utf-8"))
            assert len(root.findall(".//kml:Folder/kml:Placemark", _KML_NS)) == 2


# ── 2. Lawnmower Thermal Grid, Corridor & Multi-Battery Split ───────────────


def test_generate_grid_mission_bhadla_block_and_gsd() -> None:
    bhadla = get_site_preset("bhadla_solar_rajasthan")
    assert bhadla is not None
    block_b04 = next(a for a in bhadla.named_assets if a.name == "Block B-04 PV Array")
    assert len(block_b04.polygon) == 4

    cfg = GridSurveyConfig(
        polygon=block_b04.polygon,
        altitude_agl_m=25.0,
        row_spacing_m=18.0,
        waypoint_spacing_m=25.0,
        azimuth_deg=0.0,
        speed_mps=5.0,
        gimbal_pitch_deg=-90.0,
        capture_photos=True,
    )
    result = generate_grid_mission(cfg, mission_id="bhadla-grid-01")
    wps = result["waypoints"]
    assert len(wps) >= 60  # 240m x 240m block -> ~13 rows x ~11 waypoints
    assert result["rows_count"] >= 10
    assert result["estimated_gsd_cm_px"] <= 3.0  # IEC TS 62446-3 thermal threshold
    assert result["total_distance_m"] > 2000.0
    assert result["estimated_flight_time_s"] > 400.0
    assert result["estimated_photo_count"] == len(wps)
    assert isinstance(result["plan"], MissionPlan)

    # Every generated waypoint must lie inside Bhadla's operational boundary
    assert all(point_in_polygon(wp, bhadla.airspace.boundary.vertices) for wp in wps)

    # Verify boustrophedon alternation: row 0 goes S->N (lat increases), row 1 goes N->S (lat decreases)
    first_lon = wps[0].lon
    row0 = [wp for wp in wps if abs(wp.lon - first_lon) < 1e-6]
    assert len(row0) >= 2
    assert row0[-1].lat > row0[0].lat
    row1_start_idx = len(row0)
    assert wps[row1_start_idx + 1].lat < wps[row1_start_idx].lat

    # Rotated 35-degree scanlines also produce valid dense waypoints inside the site
    rotated = generate_grid_mission(
        cfg.model_copy(update={"azimuth_deg": 35.0}),
        mission_id="bhadla-grid-rot35",
    )
    assert len(rotated["waypoints"]) >= 50
    assert rotated["rows_count"] >= 8
    assert all(
        point_in_polygon(wp, bhadla.airspace.boundary.vertices) for wp in rotated["waypoints"]
    )


def test_generate_corridor_mission_single_and_dual_pass() -> None:
    bhadla = get_site_preset("bhadla_solar_rajasthan")
    assert bhadla is not None
    fence = next(a for a in bhadla.named_assets if a.name == "North Perimeter Fence")
    assert len(fence.polygon) >= 2

    single = generate_corridor_mission(
        fence.polygon,
        altitude_agl_m=30.0,
        width_offset_m=0.0,
        mission_id="bhadla-fence-single",
    )
    assert single["passes"] == 1
    assert len(single["waypoints"]) >= 10
    assert single["total_distance_m"] > 1000.0
    assert single["estimated_photo_count"] == len(single["waypoints"])

    dual = generate_corridor_mission(
        fence.polygon,
        altitude_agl_m=30.0,
        width_offset_m=15.0,
        mission_id="bhadla-fence-dual",
    )
    assert dual["passes"] == 2
    assert len(dual["waypoints"]) == len(single["waypoints"]) * 2
    assert dual["total_distance_m"] > single["total_distance_m"] * 1.9


def test_split_mission_by_battery_partitions_large_bhadla_grid() -> None:
    bhadla = get_site_preset("bhadla_solar_rajasthan")
    assert bhadla is not None
    block_b04 = next(a for a in bhadla.named_assets if a.name == "Block B-04 PV Array")

    grid = generate_grid_mission(
        GridSurveyConfig(
            polygon=block_b04.polygon,
            altitude_agl_m=25.0,
            row_spacing_m=18.0,
            waypoint_spacing_m=25.0,
        ),
        mission_id="bhadla-large-grid",
    )
    all_wps: list[Waypoint] = grid["waypoints"]
    home = bhadla.airspace.home
    relay_dock = bhadla.docks[1].location
    usable_range_m = 2200.0

    legs = split_mission_by_battery(
        all_wps,
        home=home,
        usable_range_m=usable_range_m,
        landing_target=relay_dock,
    )
    assert len(legs) >= 2
    # Exact order & completeness preserved for resume at completed_waypoint_idx + 1
    flattened = [wp for leg in legs for wp in leg]
    assert flattened == all_wps

    for leg in legs:
        path = [home, *leg, relay_dock]
        leg_dist = sum(haversine_m(path[i], path[i + 1]) for i in range(len(path) - 1))
        assert leg_dist <= usable_range_m

    # Guard: a single waypoint whose round-trip exceeds usable_range_m must raise ValueError
    far_wp = Waypoint(
        lat=offset_point(home, 1500.0, 0.0).lat,
        lon=home.lon,
        alt_m=25.0,
    )
    with pytest.raises(ValueError, match="exceeds usable_range_m"):
        split_mission_by_battery([far_wp], home=home, usable_range_m=2200.0)


# ── 3. Unified 5-Site Industrial Presets ────────────────────────────────────


def test_unified_five_site_presets_and_bhadla_metadata() -> None:
    sites = build_default_sites()
    assert len(sites) == 5
    by_id = {s.site_id: s for s in sites}
    assert set(by_id) == {
        "px4_sitl_yard",
        "rotterdam_refinery",
        "bhadla_solar_rajasthan",
        "mojave_solar",
        "singapore_port",
    }

    # Every site has 3 surveyed docks and a RALP pad
    for site in sites:
        assert len(site.docks) == 3
        assert site.ralp_pad is not None

    # Verify harmonized coordinates and regulatory profiles
    assert by_id["rotterdam_refinery"].airspace.home == GeoPoint(lat=51.8830, lon=4.3540)
    assert by_id["rotterdam_refinery"].regulator == "EASA_SORA"
    assert by_id["rotterdam_refinery"].airspace_zone == "U_SPACE_SPECIFIC"
    assert any(
        z.name == "East Substation NFZ" for z in by_id["rotterdam_refinery"].airspace.no_fly_zones
    )

    assert by_id["mojave_solar"].airspace.home == GeoPoint(lat=35.0110, lon=-117.8840)
    assert by_id["mojave_solar"].regulator == "FAA_PART_108"
    assert by_id["mojave_solar"].airspace_zone == "CLASS_G_LAANC"

    assert by_id["singapore_port"].airspace.home == GeoPoint(lat=1.2644, lon=103.8220)
    assert by_id["singapore_port"].regulator == "CAAS_SG"
    assert by_id["singapore_port"].airspace_zone == "CONTROLLED_PERMIT"

    bhadla = by_id["bhadla_solar_rajasthan"]
    assert bhadla.airspace.home == GeoPoint(lat=27.5390, lon=71.9150)
    assert bhadla.domain == "solar_pv_thermal"
    assert bhadla.regulator == "DGCA_INDIA"
    assert bhadla.airspace_zone == "YELLOW"
    assert bhadla.regulatory_metadata.get("permission_artefact_required") is True
    assert bhadla.max_route_m == 6000.0
    assert bhadla.max_waypoints == 120
    assert any(z.name == "HV Switchyard 220kV NFZ" for z in bhadla.airspace.no_fly_zones)
    asset_names = {a.name for a in bhadla.named_assets}
    assert {"Block B-04 PV Array", "Inverter Station 2", "North Perimeter Fence"} <= asset_names

    # Verify ~2.4 km x 2.4 km operational perimeter
    verts = bhadla.airspace.boundary.vertices
    width_m = haversine_m(verts[0], verts[1])
    height_m = haversine_m(verts[1], verts[2])
    assert 2350.0 <= width_m <= 2450.0
    assert 2350.0 <= height_m <= 2450.0


# ── 4. Configurable Safety Envelopes & Dock-to-Dock Landing Target ──────────


def test_evaluate_safety_configurable_envelope_and_landing_target() -> None:
    bhadla = get_site_preset("bhadla_solar_rajasthan")
    assert bhadla is not None
    block_b04 = next(a for a in bhadla.named_assets if a.name == "Block B-04 PV Array")

    grid = generate_grid_mission(
        GridSurveyConfig(
            polygon=block_b04.polygon,
            altitude_agl_m=25.0,
            row_spacing_m=30.0,
            waypoint_spacing_m=40.0,
        ),
        mission_id="bhadla-envelope-test",
    )
    plan: MissionPlan = grid["plan"]
    assert len(plan.waypoints) > 6  # exceeds default 6-waypoint low-risk limit

    tel = TelemetryState(
        position=bhadla.airspace.home,
        alt_m=0.0,
        battery_pct=92.0,
        wind_mps=4.0,
        gps_fix=True,
        link_ok=True,
    )

    # Default envelope keeps backward-compatible HITL escalation (>6 waypoints / >1500m)
    default_decision = evaluate_safety(plan, tel, bhadla.airspace)
    assert default_decision.approved_to_fly is True
    assert default_decision.requires_human_approval is True
    assert default_decision.risk_level == "HIGH"

    # Pre-approved utility-scale site envelope passes as LOW risk
    relay_dock = bhadla.docks[1].location  # Dock B-04 North Relay (closer to Block B-04 than home!)
    configured_decision = evaluate_safety(
        plan,
        tel,
        bhadla.airspace,
        max_low_risk_route_m=bhadla.max_route_m,
        max_low_risk_waypoints=bhadla.max_waypoints,
        landing_target=relay_dock,
    )
    assert configured_decision.approved_to_fly is True
    assert configured_decision.requires_human_approval is False
    assert configured_decision.risk_level == "LOW"
    # Relay dock is closer to Block B-04 than returning to central home dock
    assert configured_decision.total_distance_m != default_decision.total_distance_m

    # Landing target outside geofence boundary must be BLOCKED
    outside_target = offset_point(bhadla.airspace.home, 2000.0, 2000.0)
    blocked_decision = evaluate_safety(
        plan,
        tel,
        bhadla.airspace,
        max_low_risk_route_m=bhadla.max_route_m,
        max_low_risk_waypoints=bhadla.max_waypoints,
        landing_target=outside_target,
    )
    assert blocked_decision.approved_to_fly is False
    assert blocked_decision.risk_level == "BLOCKED"
    assert any("Landing target outside geofence" in r for r in blocked_decision.blocking_reasons)


# ── 5. Executor Relay, Timeout Scaling, Checkpointing & MAVSDK V2 ───────────


class _RelayFakeFlightClient:
    """Test double supporting dock-to-dock goto_location, arrival, land(), and waypoint progress."""

    def __init__(
        self,
        *,
        low_battery_at_poll: int | None = None,
        arrive_at_relay: bool = True,
    ) -> None:
        self.address = "udpout://relay-test:14580"
        self.low_battery_at_poll = low_battery_at_poll
        self.arrive_at_relay = arrive_at_relay
        self.goto_calls: list[tuple[float, float, float]] = []
        self.land_calls = 0
        self.rth_called = False
        self.capture_photos_arg: bool | None = None
        self._poll = 0
        self._armed = False
        self._landed = "ON_GROUND"
        self._mission_started = False
        self._wp_total = 0
        self._pos = GeoPoint(lat=27.5395, lon=71.9145)

    def connect(self, timeout_s: float = 30.0) -> None:
        return None

    def get_home(self) -> GeoPoint:
        return GeoPoint(lat=27.5390, lon=71.9150)

    def read_telemetry(self) -> TelemetryState:
        self._poll += 1
        battery = 90.0
        alt_m = 25.0 if self._armed else 0.0
        if (self.land_calls > 0 or self.rth_called) and self._poll >= 6:
            self._landed = "ON_GROUND"
            self._armed = False
            alt_m = 0.0
        elif (
            self.low_battery_at_poll is not None
            and self._mission_started
            and self._poll >= self.low_battery_at_poll
        ):
            battery = 20.0
        return TelemetryState(
            position=self._pos,
            alt_m=alt_m,
            battery_pct=battery,
            wind_mps=3.5,
            gps_fix=True,
            link_ok=True,
            armed=self._armed,
        )

    def arm(self) -> None:
        self._armed = True

    def takeoff(self, alt_m: float, timeout_s: float = 45.0) -> None:
        self._landed = "IN_AIR"

    def upload_and_start_mission(
        self, waypoints: list[Waypoint], *, capture_photos: bool = False
    ) -> None:
        self._mission_started = True
        self._wp_total = len(waypoints)
        self.capture_photos_arg = capture_photos

    def mission_progress(self) -> tuple[int, int]:
        # Advance 1 completed waypoint per poll starting after takeoff
        completed = max(0, min(self._poll - 2, self._wp_total))
        return completed, self._wp_total

    def is_mission_finished(self) -> bool:
        return self.low_battery_at_poll is None and self._poll >= self._wp_total + 2

    def hold(self) -> None:
        return None

    def start_mission(self) -> None:
        return None

    def goto_location(self, lat: float, lon: float, alt_m: float) -> None:
        self.goto_calls.append((lat, lon, alt_m))
        if self.arrive_at_relay:
            self._pos = GeoPoint(lat=lat, lon=lon)

    def land(self) -> None:
        self.land_calls += 1
        self._landed = "ON_GROUND"
        self._armed = False

    def return_to_launch(self) -> None:
        self.rth_called = True

    def landed_state(self) -> str:
        return self._landed

    def flight_mode(self) -> str:
        return "LAND" if self.land_calls else ("HOLD" if self.goto_calls else "MISSION")

    def close(self) -> None:
        return None


def test_executor_dock_to_dock_relay_and_timeout_estimation(tmp_path: Path) -> None:
    home = LatLon(lat=27.5390, lon=71.9150)
    relay_dock = offset_point(home, 620.0, -380.0)
    plan = MissionPlan(
        mission_id="msn-relay-01",
        instruction="Relay survey to Dock B-04",
        waypoints=[
            Waypoint(lat=home.lat + 0.001, lon=home.lon - 0.001, alt_m=25.0, speed_mps=5.0),
            Waypoint(lat=home.lat + 0.002, lon=home.lon - 0.001, alt_m=25.0, speed_mps=5.0),
            Waypoint(lat=home.lat + 0.003, lon=home.lon - 0.002, alt_m=25.0, speed_mps=5.0),
        ],
    )
    safety = SafetyDecision(
        approved_to_fly=True,
        requires_human_approval=False,
        risk_level="LOW",
        total_distance_m=950.0,
    )

    timeout_s = estimate_mission_timeout_s(plan, home, cruise_speed_mps=5.0, min_timeout_s=120.0)
    assert timeout_s >= 120.0
    # A 3000m multi-waypoint route must get a timeout well above 180s
    far_plan = MissionPlan(
        mission_id="msn-far",
        instruction="Long route",
        waypoints=[
            Waypoint(lat=offset_point(home, 1000.0, 0.0).lat, lon=home.lon, alt_m=25.0),
            Waypoint(
                lat=offset_point(home, 1000.0, 1000.0).lat,
                lon=offset_point(home, 1000.0, 1000.0).lon,
                alt_m=25.0,
            ),
        ],
    )
    assert estimate_mission_timeout_s(far_plan, home, cruise_speed_mps=5.0) > 600.0

    client = _RelayFakeFlightClient()
    log = execute_mission(
        client,
        plan,
        safety,
        landing_target=relay_dock,
        capture_photos=True,
        poll_interval_s=0.0,
        log_dir=tmp_path,
    )

    assert log.status == "COMPLETED"
    assert client.capture_photos_arg is True
    assert client.rth_called is False
    assert len(client.goto_calls) == 1
    assert client.goto_calls[0] == (relay_dock.lat, relay_dock.lon, 25.0)
    assert client.land_calls == 1
    assert log.completed_waypoint_idx == 2  # 0-based index of final (3rd) waypoint
    stages = [e.stage for e in log.events]
    assert "RELAY_LANDING_COMMANDED" in stages
    assert "RELAY_ARRIVED" in stages
    assert "LAND_COMMANDED" in stages
    assert "LANDED" in stages
    assert "RTH_COMMANDED" not in stages

    # Relay arrival timeout still commands land() and marks mission FAILED
    timeout_client = _RelayFakeFlightClient(arrive_at_relay=False)
    timeout_log = execute_mission(
        timeout_client,
        plan,
        safety,
        landing_target=relay_dock,
        poll_interval_s=0.01,
        relay_timeout_s=0.04,
        log_dir=tmp_path,
    )
    assert timeout_log.status == "FAILED"
    assert timeout_client.land_calls == 1
    assert "RELAY_ARRIVAL_TIMEOUT" in [e.stage for e in timeout_log.events]


def test_executor_checkpoint_completed_waypoint_idx_on_midflight_rth(tmp_path: Path) -> None:
    home = LatLon(lat=27.5390, lon=71.9150)
    plan = MissionPlan(
        mission_id="msn-checkpoint-01",
        instruction="Multi-battery resume test",
        waypoints=[
            Waypoint(lat=home.lat + 0.0005 * i, lon=home.lon, alt_m=25.0, speed_mps=5.0)
            for i in range(1, 6)
        ],
    )
    safety = SafetyDecision(
        approved_to_fly=True,
        requires_human_approval=False,
        risk_level="LOW",
        total_distance_m=600.0,
    )
    # Trigger low battery at poll 5 (after poll 3 completed wp 0 and poll 4 completed wp 1)
    client = _RelayFakeFlightClient(low_battery_at_poll=5)
    log = execute_mission(
        client,
        plan,
        safety,
        min_battery_rth_pct=25.0,
        poll_interval_s=0.0,
        log_dir=tmp_path,
    )
    assert log.status == "AUTO_RTH_TRIGGERED"
    assert client.rth_called is True
    assert log.completed_waypoint_idx == 1  # wp[0] and wp[1] done -> resume at wp[2]
    resume_slice = plan.waypoints[log.completed_waypoint_idx + 1 :]
    assert len(resume_slice) == 3


def test_mavsdk_client_v2_goto_camera_and_wind_override() -> None:
    client = MavsdkClient("udpout://127.0.0.1:14580", wind_mps=6.4)
    recorded_goto: list[tuple[float, float, float, float]] = []
    uploaded_plans: list[object] = []

    class _FakeAction:
        def __init__(self) -> None:
            self.land_called = False

        def goto_location(self, lat: float, lon: float, abs_alt: float, yaw: float) -> None:
            recorded_goto.append((lat, lon, abs_alt, yaw))

        def land(self) -> None:
            self.land_called = True

    class _FakeTelemetry:
        def home(self):
            return SimpleNamespace(
                latitude_deg=27.5390,
                longitude_deg=71.9150,
                absolute_altitude_m=210.0,
            )

        def position(self):
            return SimpleNamespace(
                latitude_deg=27.5390,
                longitude_deg=71.9150,
                absolute_altitude_m=235.0,
                relative_altitude_m=25.0,
            )

        def battery(self):
            return SimpleNamespace(remaining_percent=84.0, voltage_v=22.2)

        def gps_info(self):
            return SimpleNamespace(fix_type=FixType.FIX_3D)

        def armed(self) -> bool:
            return True

    class _FakeMission:
        def clear_mission(self) -> None:
            return None

        def set_return_to_launch_after_mission(self, flag: bool) -> None:
            assert flag is False

        def upload_mission(self, mav_plan) -> None:
            uploaded_plans.append(mav_plan)

    client._system = SimpleNamespace(is_connected=lambda: True)
    client._action = _FakeAction()  # type: ignore[assignment]
    client._telemetry = _FakeTelemetry()  # type: ignore[assignment]
    client._mission = _FakeMission()  # type: ignore[assignment]

    # 1. Wind override honored (init, setter, and per-call)
    tel_init = client.read_telemetry()
    assert tel_init.wind_mps == 6.4
    client.set_wind_override(8.2)
    assert client.read_telemetry().wind_mps == 8.2
    assert client.read_telemetry(wind_mps=3.1).wind_mps == 3.1

    # 2. goto_location computes abs_alt = home_abs_alt (210) + alt_m (25) = 235
    client.goto_location(27.5420, 71.9120, 25.0)
    assert len(recorded_goto) == 1
    lat, lon, abs_alt, yaw = recorded_goto[0]
    assert lat == 27.5420
    assert lon == 71.9120
    assert abs_alt == 235.0
    assert math.isnan(yaw)

    # 3. upload_mission sets CameraAction.TAKE_PHOTO when capture_photos=True
    wps = [Waypoint(lat=27.5400, lon=71.9150, alt_m=25.0, speed_mps=5.0)]
    client.upload_mission(wps, capture_photos=True)
    client.upload_mission(wps, capture_photos=False)
    assert len(uploaded_plans) == 2
    assert uploaded_plans[0].mission_items[0].camera_action == MissionItem.CameraAction.TAKE_PHOTO
    assert uploaded_plans[1].mission_items[0].camera_action == MissionItem.CameraAction.NONE

    # 4. land() forwards to MAVSDK action.land()
    client.land()
    assert client._action.land_called is True  # type: ignore[union-attr]
