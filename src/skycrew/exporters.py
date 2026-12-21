"""Standards-compliant SkyCrew mission exporters: QGC .plan, MAVLink WPL 110, GeoJSON & ROS 2 Path."""

from __future__ import annotations

import math
from typing import Any

from skycrew.models import AirspaceConfig, GeoPoint


def _latlon_to_enu(point: GeoPoint, origin: GeoPoint) -> tuple[float, float]:
    """Convert WGS-84 point to local East/North meters relative to origin."""
    earth_r = 6_371_000.0
    north_m = math.radians(point.lat - origin.lat) * earth_r
    east_m = math.radians(point.lon - origin.lon) * earth_r * math.cos(math.radians(origin.lat))
    return east_m, north_m


def _extract_waypoints(mission: dict[str, Any]) -> list[dict[str, Any]]:
    plan = mission.get("plan") or {}
    waypoints = plan.get("waypoints") or []
    return list(waypoints)


def export_qgc_plan(mission: dict[str, Any], airspace: AirspaceConfig) -> dict[str, Any]:
    """Export mission waypoints & geofences in QGroundControl `.plan` JSON format."""
    items: list[dict[str, Any]] = []
    do_jump_id = 1
    waypoints = _extract_waypoints(mission)

    # Initial takeoff item at home if waypoints exist
    if waypoints:
        first_alt = float(waypoints[0].get("alt_m", 30.0))
        items.append(
            {
                "AMSLAltAboveTerrain": None,
                "Altitude": first_alt,
                "AltitudeMode": 1,
                "autoContinue": True,
                "command": 22,  # MAV_CMD_NAV_TAKEOFF
                "doJumpId": do_jump_id,
                "frame": 3,
                "params": [15, 0, 0, 0, airspace.home.lat, airspace.home.lon, first_alt],
                "type": "SimpleItem",
            }
        )
        do_jump_id += 1

    for wp in waypoints:
        action = str(wp.get("action", "INSPECT"))
        alt_m = float(wp.get("alt_m", 30.0))
        lat = float(wp["lat"])
        lon = float(wp["lon"])
        hold_s = 3 if action == "INSPECT" else (5 if action == "HOVER" else 0)
        items.append(
            {
                "AMSLAltAboveTerrain": None,
                "Altitude": alt_m,
                "AltitudeMode": 1,
                "autoContinue": True,
                "command": 16,  # MAV_CMD_NAV_WAYPOINT
                "doJumpId": do_jump_id,
                "frame": 3,
                "params": [hold_s, 2.0, 0, 0, lat, lon, alt_m],
                "type": "SimpleItem",
            }
        )
        do_jump_id += 1

    # MAV_CMD_NAV_RETURN_TO_LAUNCH = 20
    items.append(
        {
            "autoContinue": True,
            "command": 20,
            "doJumpId": do_jump_id,
            "frame": 2,
            "params": [0, 0, 0, 0, 0, 0, 0],
            "type": "SimpleItem",
        }
    )

    polygons: list[dict[str, Any]] = [
        {
            "inclusion": True,
            "polygon": [[p.lat, p.lon] for p in airspace.boundary.vertices],
            "version": 1,
        }
    ]
    for nfz in airspace.no_fly_zones:
        polygons.append(
            {
                "inclusion": False,
                "polygon": [[p.lat, p.lon] for p in nfz.vertices],
                "version": 1,
            }
        )

    cruise_speed = float(waypoints[0].get("speed_mps", 6.0)) if waypoints else 6.0

    return {
        "fileType": "Plan",
        "version": 1,
        "groundStation": "SkyCrew",
        "mission": {
            "cruiseSpeed": cruise_speed,
            "firmwareType": 12,  # PX4 Pro
            "globalPlanAltitudeMode": 1,
            "hoverSpeed": 5,
            "items": items,
            "plannedHomePosition": [airspace.home.lat, airspace.home.lon, 0],
            "vehicleType": 2,
            "version": 2,
        },
        "geoFence": {
            "circles": [],
            "polygons": polygons,
            "version": 2,
        },
        "rallyPoints": {"points": [], "version": 2},
        "metadata": {
            "mission_id": mission.get("mission_id"),
            "site_name": airspace.site_name,
            "status": mission.get("status"),
        },
    }


def export_mavlink_waypoints(mission: dict[str, Any], airspace: AirspaceConfig) -> str:
    """Export mission in MAVLink QGC WPL 110 tab-delimited waypoint format."""
    lines = ["QGC WPL 110"]
    waypoints = _extract_waypoints(mission)
    seq = 0

    # Seq 0: Home position
    lines.append(
        f"{seq}\t1\t0\t16\t0\t0\t0\t0\t{airspace.home.lat:.7f}\t{airspace.home.lon:.7f}\t0.00\t1"
    )
    seq += 1

    if waypoints:
        first_alt = float(waypoints[0].get("alt_m", 30.0))
        lines.append(
            f"{seq}\t0\t3\t22\t15\t0\t0\t0.0\t{airspace.home.lat:.7f}\t{airspace.home.lon:.7f}\t{first_alt:.2f}\t1"
        )
        seq += 1

    for wp in waypoints:
        action = str(wp.get("action", "INSPECT"))
        hold = 3 if action == "INSPECT" else (5 if action == "HOVER" else 0)
        lat = float(wp["lat"])
        lon = float(wp["lon"])
        alt_m = float(wp.get("alt_m", 30.0))
        lines.append(
            f"{seq}\t0\t3\t16\t{hold}\t2\t0\t0.0\t{lat:.7f}\t{lon:.7f}\t{alt_m:.2f}\t1"
        )
        seq += 1

    # RTL
    lines.append(
        f"{seq}\t0\t3\t20\t0\t0\t0\t0.0\t{airspace.home.lat:.7f}\t{airspace.home.lon:.7f}\t0.00\t1"
    )
    return "\n".join(lines) + "\n"


def export_geojson(airspace: AirspaceConfig, mission: dict[str, Any] | None = None) -> dict[str, Any]:
    """Export site boundary, No-Fly Zones, home, and optional mission route as RFC 7946 GeoJSON."""
    features: list[dict[str, Any]] = []

    boundary_coords = [[p.lon, p.lat] for p in airspace.boundary.vertices]
    if boundary_coords:
        boundary_coords.append(boundary_coords[0])
    features.append(
        {
            "type": "Feature",
            "properties": {
                "kind": "site_boundary",
                "name": airspace.boundary.name,
                "site_name": airspace.site_name,
            },
            "geometry": {"type": "Polygon", "coordinates": [boundary_coords]},
        }
    )

    for nfz in airspace.no_fly_zones:
        coords = [[p.lon, p.lat] for p in nfz.vertices]
        if coords:
            coords.append(coords[0])
        features.append(
            {
                "type": "Feature",
                "properties": {"kind": "no_fly_zone", "name": nfz.name},
                "geometry": {"type": "Polygon", "coordinates": [coords]},
            }
        )

    features.append(
        {
            "type": "Feature",
            "properties": {"kind": "home", "site_name": airspace.site_name},
            "geometry": {
                "type": "Point",
                "coordinates": [airspace.home.lon, airspace.home.lat],
            },
        }
    )

    waypoints = _extract_waypoints(mission) if mission else []
    if waypoints and mission is not None:
        route_coords = [[airspace.home.lon, airspace.home.lat, 0.0]]
        route_coords.extend(
            [[float(wp["lon"]), float(wp["lat"]), float(wp.get("alt_m", 30.0))] for wp in waypoints]
        )
        route_coords.append([airspace.home.lon, airspace.home.lat, 0.0])
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "kind": "outbound_route",
                    "mission_id": mission.get("mission_id"),
                    "status": mission.get("status"),
                },
                "geometry": {"type": "LineString", "coordinates": route_coords},
            }
        )
        for idx, wp in enumerate(waypoints, start=1):
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "waypoint",
                        "seq": idx,
                        "action": wp.get("action", "INSPECT"),
                        "alt_m": wp.get("alt_m", 30.0),
                        "speed_mps": wp.get("speed_mps", 6.0),
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [
                            float(wp["lon"]),
                            float(wp["lat"]),
                            float(wp.get("alt_m", 30.0)),
                        ],
                    },
                }
            )

    return {"type": "FeatureCollection", "features": features}


def export_ros2_nav_path(mission: dict[str, Any], airspace: AirspaceConfig) -> dict[str, Any]:
    """Export mission waypoints as a ROS 2 `nav_msgs/msg/Path` JSON document in ENU `map` frame."""
    waypoints = _extract_waypoints(mission)
    poses: list[dict[str, Any]] = []

    prev_e, prev_n = 0.0, 0.0
    for wp in waypoints:
        pt = GeoPoint(lat=float(wp["lat"]), lon=float(wp["lon"]))
        east_m, north_m = _latlon_to_enu(pt, airspace.home)
        yaw_rad = math.atan2(north_m - prev_n, east_m - prev_e) if (east_m != prev_e or north_m != prev_n) else 0.0
        qz = round(math.sin(yaw_rad * 0.5), 6)
        qw = round(math.cos(yaw_rad * 0.5), 6)
        poses.append(
            {
                "header": {"frame_id": "map"},
                "action": wp.get("action", "INSPECT"),
                "pose": {
                    "position": {
                        "x": round(east_m, 3),
                        "y": round(north_m, 3),
                        "z": round(float(wp.get("alt_m", 30.0)), 3),
                    },
                    "orientation": {"x": 0.0, "y": 0.0, "z": qz, "w": qw},
                },
            }
        )
        prev_e, prev_n = east_m, north_m

    return {
        "ros2_msg_type": "nav_msgs/msg/Path",
        "mission_id": mission.get("mission_id"),
        "site_name": airspace.site_name,
        "header": {
            "frame_id": "map",
            "stamp": mission.get("created_at"),
        },
        "origin_wgs84": {"lat": airspace.home.lat, "lon": airspace.home.lon},
        "poses": poses,
    }
