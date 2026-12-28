"""Unit tests for unified SkyCrew features: SQLite store, presets, audit chain, exporters, and headless API."""

from __future__ import annotations

import concurrent.futures
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from skycrew.api import create_app
from skycrew.exporters import (
    export_geojson,
    export_mavlink_waypoints,
    export_qgc_plan,
    export_ros2_nav_path,
)
from skycrew.models import GeofencePolygon, GeoPoint, MissionPlan, Waypoint
from skycrew.sites.presets import build_default_sites
from skycrew.storage import SkyCrewStore


class _StubPlanner:
    def plan_mission(self, *, mission_id: str, instruction: str, home: GeoPoint):
        return (
            MissionPlan(
                mission_id=mission_id,
                instruction=instruction,
                waypoints=[
                    Waypoint(lat=home.lat + 0.0003, lon=home.lon, alt_m=40.0, action="INSPECT"),
                    Waypoint(
                        lat=home.lat + 0.0003, lon=home.lon + 0.0003, alt_m=40.0, action="HOVER"
                    ),
                ],
                sop_citations=["SOP-001"],
                rationale="Within operational perimeter and below 80m HITL threshold.",
            ),
            [{"tool": "search_sops", "hits": ["SOP-001"]}],
        )


class _StubRag:
    def ask(self, query: str, *, top_k: int = 5):
        return SimpleNamespace(
            query=query,
            answer="Ceiling is 120m [SOP-001].",
            citations=["SOP-001"],
            retrieved_sources=["SOP-001"],
            abstained=False,
            latency_ms=10.0,
            input_tokens=50,
            output_tokens=10,
        )


def test_store_sites_missions_and_tamper_evident_audit(tmp_path: Path) -> None:
    db_file = tmp_path / "skycrew.db"
    store = SkyCrewStore(db_file)

    sites = store.list_sites()
    assert len(sites) == 5
    assert store.get_active_site().site_id == "px4_sitl_yard"

    activated = store.activate_site("rotterdam_refinery")
    assert activated.is_active is True
    assert store.get_active_site().site_id == "rotterdam_refinery"

    nfz = GeofencePolygon(
        name="Test Temporary NFZ",
        vertices=[
            GeoPoint(lat=51.8831, lon=4.3541),
            GeoPoint(lat=51.8831, lon=4.3545),
            GeoPoint(lat=51.8835, lon=4.3545),
        ],
    )
    updated = store.add_nfz("rotterdam_refinery", nfz)
    assert any(z.name == "Test Temporary NFZ" for z in updated.airspace.no_fly_zones)
    removed = store.remove_nfz("rotterdam_refinery", "Test Temporary NFZ")
    assert all(z.name != "Test Temporary NFZ" for z in removed.airspace.no_fly_zones)

    store.upsert_mission(
        {
            "mission_id": "msn-persist-1",
            "site_id": "rotterdam_refinery",
            "instruction": "Inspect tank farm",
            "status": "COMPLETED",
            "created_at": "2026-12-07T00:00:00+00:00",
            "updated_at": "2026-12-07T00:01:00+00:00",
        },
        site_id="rotterdam_refinery",
    )

    e1 = store.append_audit("MISSION_STARTED", mission_id="msn-persist-1", actor="operator")
    e2 = store.append_audit(
        "MISSION_COMPLETED",
        mission_id="msn-persist-1",
        actor="executor",
        detail={"alt_m": 40.0},
    )
    assert e2["prev_hash"] == e1["entry_hash"]
    check = store.verify_audit_chain()
    assert check["valid"] is True
    assert check["checked_entries"] == 2
    store.close()

    # Reopen from disk to verify persistence and tamper detection
    reopened = SkyCrewStore(db_file)
    assert reopened.get_active_site().site_id == "rotterdam_refinery"
    loaded_mission = reopened.get_mission("msn-persist-1")
    assert loaded_mission is not None
    assert loaded_mission["status"] == "COMPLETED"
    assert reopened.verify_audit_chain()["valid"] is True

    # Simulate tampering on row 1
    reopened._conn.execute(
        "UPDATE audit_ledger SET actor = 'attacker' WHERE seq = ?",
        (e1["seq"],),
    )
    reopened._conn.commit()
    tampered = reopened.verify_audit_chain()
    assert tampered["valid"] is False
    assert tampered["broken_seq"] == e1["seq"]
    reopened.close()


def test_exporters_output_valid_standards_formats() -> None:
    site = build_default_sites()[0]
    home = site.airspace.home
    mission = {
        "mission_id": "msn-exp-1",
        "status": "COMPLETED",
        "created_at": "2026-12-07T00:00:00+00:00",
        "plan": {
            "waypoints": [
                {
                    "lat": home.lat + 0.0002,
                    "lon": home.lon,
                    "alt_m": 35.0,
                    "speed_mps": 6.0,
                    "action": "INSPECT",
                },
                {
                    "lat": home.lat + 0.0002,
                    "lon": home.lon + 0.0002,
                    "alt_m": 35.0,
                    "speed_mps": 6.0,
                    "action": "HOVER",
                },
            ]
        },
    }

    qgc = export_qgc_plan(mission, site.airspace)
    assert qgc["fileType"] == "Plan"
    assert qgc["groundStation"] == "SkyCrew"
    assert len(qgc["mission"]["items"]) == 4  # takeoff + 2 wps + RTL
    assert len(qgc["geoFence"]["polygons"]) == 2  # 1 inclusion + 1 NFZ

    wpl = export_mavlink_waypoints(mission, site.airspace)
    assert wpl.startswith("QGC WPL 110\n")
    assert len(wpl.strip().splitlines()) == 6

    geo = export_geojson(site.airspace, mission)
    assert geo["type"] == "FeatureCollection"
    kinds = {f["properties"]["kind"] for f in geo["features"]}
    assert {"site_boundary", "no_fly_zone", "home", "outbound_route", "waypoint"} <= kinds

    ros2 = export_ros2_nav_path(mission, site.airspace)
    assert ros2["ros2_msg_type"] == "nav_msgs/msg/Path"
    assert len(ros2["poses"]) == 2
    assert ros2["poses"][0]["pose"]["position"]["z"] == 35.0


def test_api_sites_audit_exports_and_root_descriptor(tmp_path: Path) -> None:
    db_file = tmp_path / "api_state.db"
    app = create_app(
        api_key="test-key",
        rag_assistant=_StubRag(),
        planner_agent=_StubPlanner(),
        enable_tracing=False,
        db_path=db_file,
    )
    client = TestClient(app)
    headers = {"X-API-Key": "test-key"}

    # Public JSON service descriptor & health (headless core engine — no static UI mounted)
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    root_body = root_resp.json()
    assert root_body["service"] == "skycrew-core"
    assert root_body["role"] == "headless-flight-safety-engine"
    assert root_body["docs"] == "/docs"
    assert root_body["health"] == "/health"
    assert root_body["ui"] == "https://github.com/aryanhood/skycrew-ai"
    assert client.get("/health").status_code == 200

    # Protected endpoints reject unauthenticated requests
    for path in ("/auth/check", "/sites", "/missions", "/audit/ledger", "/audit/verify"):
        assert client.get(path).status_code == 401

    assert client.get("/auth/check", headers=headers).json()["authenticated"] is True

    # Site management
    sites = client.get("/sites", headers=headers).json()
    assert len(sites) == 5
    act = client.post("/sites/mojave_solar/activate", headers=headers)
    assert act.status_code == 200
    assert act.json()["is_active"] is True

    # Plan check with site_id + audit check
    chk = client.post(
        "/missions/plan-and-check",
        headers=headers,
        json={"instruction": "Inspect solar row", "site_id": "mojave_solar"},
    )
    assert chk.status_code == 200
    assert chk.json()["site_id"] == "mojave_solar"

    # Persist a mission via store and test export endpoints
    store = SkyCrewStore(db_file)
    home = sites[0]["airspace"]["home"]
    store.upsert_mission(
        {
            "mission_id": "msn-api-exp",
            "site_id": "px4_sitl_yard",
            "instruction": "Inspect north gate",
            "status": "COMPLETED",
            "created_at": "2026-12-07T00:00:00+00:00",
            "updated_at": "2026-12-07T00:01:00+00:00",
            "plan": {
                "waypoints": [
                    {
                        "lat": home["lat"] + 0.0002,
                        "lon": home["lon"],
                        "alt_m": 30.0,
                        "speed_mps": 6.0,
                        "action": "INSPECT",
                    }
                ]
            },
        },
        site_id="px4_sitl_yard",
    )
    store.close()

    assert len(client.get("/missions", headers=headers).json()) >= 1
    assert (
        client.get("/missions/msn-api-exp/export/qgc", headers=headers).json()["fileType"] == "Plan"
    )
    assert "QGC WPL 110" in client.get("/missions/msn-api-exp/export/wpl", headers=headers).text
    assert (
        client.get("/missions/msn-api-exp/export/geojson", headers=headers).json()["type"]
        == "FeatureCollection"
    )
    assert (
        client.get("/missions/msn-api-exp/export/ros2", headers=headers).json()["ros2_msg_type"]
        == "nav_msgs/msg/Path"
    )
    assert client.get("/missions/msn-api-exp/export/bad", headers=headers).status_code == 400

    ledger = client.get("/audit/ledger", headers=headers).json()
    assert len(ledger) >= 2
    assert client.get("/audit/verify", headers=headers).json()["valid"] is True

    # Dynamic NFZ add & delete via API + audit chain stays valid
    nfz_body = {
        "name": "API Temp Crane NFZ",
        "vertices": [
            {"lat": 35.0112, "lon": -117.9808},
            {"lat": 35.0112, "lon": -117.9802},
            {"lat": 35.0118, "lon": -117.9802},
        ],
    }
    added = client.post("/sites/mojave_solar/nfz", headers=headers, json=nfz_body)
    assert added.status_code == 200
    assert any(z["name"] == "API Temp Crane NFZ" for z in added.json()["airspace"]["no_fly_zones"])

    deleted = client.delete("/sites/mojave_solar/nfz/API Temp Crane NFZ", headers=headers)
    assert deleted.status_code == 200
    assert all(
        z["name"] != "API Temp Crane NFZ" for z in deleted.json()["airspace"]["no_fly_zones"]
    )
    assert client.get("/audit/verify", headers=headers).json()["valid"] is True


def test_storage_hardening_busy_timeout_unique_prev_hash_migration_and_concurrency(
    tmp_path: Path,
) -> None:
    # 1. Legacy database created without UNIQUE(prev_hash) migrates cleanly
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.execute(
        """
        CREATE TABLE audit_ledger (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            mission_id TEXT,
            actor TEXT NOT NULL,
            detail_json TEXT NOT NULL,
            prev_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    store = SkyCrewStore(legacy_db)
    try:
        # PRAGMA busy_timeout == 5000
        busy_timeout = store._conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert int(busy_timeout) == 5000

        # Append an entry then confirm UNIQUE(prev_hash) blocks duplicate prev_hash
        e1 = store.append_audit("TEST_EVENT", actor="tester")
        with pytest.raises(sqlite3.IntegrityError):
            store._conn.execute(
                """
                INSERT INTO audit_ledger (timestamp, event_type, mission_id, actor, detail_json, prev_hash, entry_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    e1["timestamp"],
                    "FORK_EVENT",
                    None,
                    "attacker",
                    "{}",
                    e1["prev_hash"],
                    "deadbeef" * 8,
                ),
            )

        # Concurrent audit appends + concurrent add_nfz/remove_nfz preserve valid chain & consistency
        def _append_worker(idx: int) -> None:
            store.append_audit("CONCURRENT_EVT", mission_id=f"m-{idx}", actor="worker")

        def _nfz_worker(idx: int) -> None:
            nfz = GeofencePolygon(
                name=f"Concurrent NFZ {idx}",
                vertices=[
                    GeoPoint(lat=47.3970, lon=8.5450),
                    GeoPoint(lat=47.3970, lon=8.5455),
                    GeoPoint(lat=47.3975, lon=8.5455),
                ],
            )
            store.add_nfz("px4_sitl_yard", nfz)
            store.remove_nfz("px4_sitl_yard", nfz.name)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_append_worker, i) for i in range(12)] + [
                pool.submit(_nfz_worker, i) for i in range(6)
            ]
            for fut in futs:
                fut.result()

        check = store.verify_audit_chain()
        assert check["valid"] is True
        assert check["checked_entries"] == 13
    finally:
        store.close()
