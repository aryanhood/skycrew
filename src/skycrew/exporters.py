"""Standards-compliant SkyCrew mission exporters: QGC .plan, MAVLink WPL 110, GeoJSON, ROS 2 Path & DJI WPML .kmz."""

from __future__ import annotations

import io
import math
import time
import zipfile
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from skycrew.models import AirspaceConfig, GeoPoint, LatLon, MissionPlan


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
        lines.append(f"{seq}\t0\t3\t16\t{hold}\t2\t0\t0.0\t{lat:.7f}\t{lon:.7f}\t{alt_m:.2f}\t1")
        seq += 1

    # RTL
    lines.append(
        f"{seq}\t0\t3\t20\t0\t0\t0\t0.0\t{airspace.home.lat:.7f}\t{airspace.home.lon:.7f}\t0.00\t1"
    )
    return "\n".join(lines) + "\n"


def export_geojson(
    airspace: AirspaceConfig, mission: dict[str, Any] | None = None
) -> dict[str, Any]:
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
        yaw_rad = (
            math.atan2(north_m - prev_n, east_m - prev_e)
            if (east_m != prev_e or north_m != prev_n)
            else 0.0
        )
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


def _haversine_m(a: LatLon, b: LatLon) -> float:
    earth_r = 6_371_000.0
    lat1 = math.radians(a.lat)
    lat2 = math.radians(b.lat)
    dlat = lat2 - lat1
    dlon = math.radians(b.lon - a.lon)
    h = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * earth_r * math.asin(min(1.0, math.sqrt(h)))


def _wpml_mission_config_xml(
    cruise_speed_mps: float,
    home: LatLon | None,
) -> str:
    ref_point_xml = ""
    if home is not None:
        ref_point_xml = f"\n      <wpml:takeOffRefPoint>{home.lat:.7f},{home.lon:.7f},0.00</wpml:takeOffRefPoint>"
    return (
        "    <wpml:missionConfig>\n"
        "      <wpml:flyToWaylineMode>safely</wpml:flyToWaylineMode>\n"
        "      <wpml:finishAction>goHome</wpml:finishAction>\n"
        "      <wpml:exitOnRCLost>executeLostAction</wpml:exitOnRCLost>\n"
        "      <wpml:executeRCLostAction>goBack</wpml:executeRCLostAction>\n"
        "      <wpml:takeOffSecurityHeight>20.0</wpml:takeOffSecurityHeight>\n"
        f"      <wpml:globalTransitionalSpeed>{cruise_speed_mps:.2f}</wpml:globalTransitionalSpeed>\n"
        "      <wpml:droneInfo>\n"
        "        <wpml:droneEnumValue>77</wpml:droneEnumValue>\n"
        "        <wpml:droneSubEnumValue>0</wpml:droneSubEnumValue>\n"
        "      </wpml:droneInfo>\n"
        "      <wpml:payloadInfo>\n"
        "        <wpml:payloadEnumValue>53</wpml:payloadEnumValue>\n"
        "        <wpml:payloadSubEnumValue>0</wpml:payloadSubEnumValue>\n"
        "        <wpml:payloadPositionIndex>0</wpml:payloadPositionIndex>\n"
        "      </wpml:payloadInfo>"
        f"{ref_point_xml}\n"
        "    </wpml:missionConfig>"
    )


def _wpml_action_group_xml(
    wp_index: int,
    gimbal_pitch_deg: float,
    take_photo: bool,
) -> str:
    actions: list[str] = [
        (
            "          <wpml:action>\n"
            "            <wpml:actionId>0</wpml:actionId>\n"
            "            <wpml:actionActuatorFunc>gimbalRotate</wpml:actionActuatorFunc>\n"
            "            <wpml:actionActuatorFuncParam>\n"
            "              <wpml:gimbalHeadingYawBase>aircraft</wpml:gimbalHeadingYawBase>\n"
            "              <wpml:gimbalRotateMode>absoluteAngle</wpml:gimbalRotateMode>\n"
            "              <wpml:gimbalPitchRotateEnable>1</wpml:gimbalPitchRotateEnable>\n"
            f"              <wpml:gimbalPitchRotateAngle>{gimbal_pitch_deg:.1f}</wpml:gimbalPitchRotateAngle>\n"
            "              <wpml:gimbalRollRotateEnable>0</wpml:gimbalRollRotateEnable>\n"
            "              <wpml:gimbalYawRotateEnable>0</wpml:gimbalYawRotateEnable>\n"
            "              <wpml:gimbalRotateTimeEnable>0</wpml:gimbalRotateTimeEnable>\n"
            "              <wpml:payloadPositionIndex>0</wpml:payloadPositionIndex>\n"
            "            </wpml:actionActuatorFuncParam>\n"
            "          </wpml:action>"
        )
    ]
    if take_photo:
        actions.append(
            "          <wpml:action>\n"
            "            <wpml:actionId>1</wpml:actionId>\n"
            "            <wpml:actionActuatorFunc>takePhoto</wpml:actionActuatorFunc>\n"
            "            <wpml:actionActuatorFuncParam>\n"
            "              <wpml:payloadPositionIndex>0</wpml:payloadPositionIndex>\n"
            "              <wpml:useGlobalPayloadLensIndex>1</wpml:useGlobalPayloadLensIndex>\n"
            "            </wpml:actionActuatorFuncParam>\n"
            "          </wpml:action>"
        )
    joined_actions = "\n".join(actions)
    return (
        "        <wpml:actionGroup>\n"
        f"          <wpml:actionGroupId>{wp_index}</wpml:actionGroupId>\n"
        f"          <wpml:actionGroupStartIndex>{wp_index}</wpml:actionGroupStartIndex>\n"
        f"          <wpml:actionGroupEndIndex>{wp_index}</wpml:actionGroupEndIndex>\n"
        "          <wpml:actionGroupMode>sequence</wpml:actionGroupMode>\n"
        "          <wpml:actionTrigger>\n"
        "            <wpml:actionTriggerType>reachPoint</wpml:actionTriggerType>\n"
        "          </wpml:actionTrigger>\n"
        f"{joined_actions}\n"
        "        </wpml:actionGroup>"
    )


def export_dji_wpml_kmz(
    plan: MissionPlan,
    *,
    home: LatLon | None = None,
    cruise_speed_mps: float = 5.0,
    gimbal_pitch_deg: float = -90.0,
    take_photo_at_waypoints: bool = True,
) -> bytes:
    """Export a MissionPlan as an in-memory DJI WPML 1.0.2 `.kmz` ZIP archive.

    Produces `wpmz/template.kml` and `wpmz/waylines.wpml` compatible with
    DJI Pilot 2, FlightHub 2, and DJI Dock 2/3 mission import.
    """
    now_ms = int(time.time() * 1000)
    safe_mission_id = xml_escape(plan.mission_id)
    default_alt = float(plan.waypoints[0].alt_m) if plan.waypoints else 25.0
    effective_cruise = max(0.5, float(cruise_speed_mps))

    total_distance_m = 0.0
    if plan.waypoints:
        path_pts: list[LatLon] = []
        if home is not None:
            path_pts.append(home)
        path_pts.extend(plan.waypoints)
        if home is not None:
            path_pts.append(home)
        for idx in range(len(path_pts) - 1):
            total_distance_m += _haversine_m(path_pts[idx], path_pts[idx + 1])
    est_duration_s = total_distance_m / effective_cruise + len(plan.waypoints) * (
        2.0 if take_photo_at_waypoints else 0.5
    )

    mission_cfg_xml = _wpml_mission_config_xml(effective_cruise, home)

    template_placemarks: list[str] = []
    wayline_placemarks: list[str] = []
    for idx, wp in enumerate(plan.waypoints):
        wp_speed = float(wp.speed_mps) if wp.speed_mps > 0 else effective_cruise
        action_group_xml = _wpml_action_group_xml(
            idx,
            gimbal_pitch_deg=gimbal_pitch_deg,
            take_photo=take_photo_at_waypoints,
        )
        template_placemarks.append(
            "      <Placemark>\n"
            "        <Point>\n"
            f"          <coordinates>{wp.lon:.7f},{wp.lat:.7f}</coordinates>\n"
            "        </Point>\n"
            f"        <wpml:index>{idx}</wpml:index>\n"
            f"        <wpml:ellipsoidHeight>{wp.alt_m:.2f}</wpml:ellipsoidHeight>\n"
            f"        <wpml:height>{wp.alt_m:.2f}</wpml:height>\n"
            "        <wpml:useGlobalHeight>0</wpml:useGlobalHeight>\n"
            "        <wpml:useGlobalSpeed>0</wpml:useGlobalSpeed>\n"
            f"        <wpml:waypointSpeed>{wp_speed:.2f}</wpml:waypointSpeed>\n"
            f"        <wpml:gimbalPitchAngle>{gimbal_pitch_deg:.1f}</wpml:gimbalPitchAngle>\n"
            f"{action_group_xml}\n"
            "      </Placemark>"
        )
        wayline_placemarks.append(
            "      <Placemark>\n"
            "        <Point>\n"
            f"          <coordinates>{wp.lon:.7f},{wp.lat:.7f}</coordinates>\n"
            "        </Point>\n"
            f"        <wpml:index>{idx}</wpml:index>\n"
            f"        <wpml:executeHeight>{wp.alt_m:.2f}</wpml:executeHeight>\n"
            f"        <wpml:waypointSpeed>{wp_speed:.2f}</wpml:waypointSpeed>\n"
            "        <wpml:waypointHeadingParam>\n"
            "          <wpml:waypointHeadingMode>followWayline</wpml:waypointHeadingMode>\n"
            "          <wpml:waypointHeadingAngle>0</wpml:waypointHeadingAngle>\n"
            "          <wpml:waypointHeadingPathMode>followBadArc</wpml:waypointHeadingPathMode>\n"
            "        </wpml:waypointHeadingParam>\n"
            "        <wpml:waypointTurnParam>\n"
            "          <wpml:waypointTurnMode>toPointAndStopWithDiscontinuityCurvature</wpml:waypointTurnMode>\n"
            "          <wpml:waypointTurnDampingDist>0.0</wpml:waypointTurnDampingDist>\n"
            "        </wpml:waypointTurnParam>\n"
            "        <wpml:useStraightLine>1</wpml:useStraightLine>\n"
            f"{action_group_xml}\n"
            "      </Placemark>"
        )

    template_pm_block = ("\n" + "\n".join(template_placemarks)) if template_placemarks else ""
    wayline_pm_block = ("\n" + "\n".join(wayline_placemarks)) if wayline_placemarks else ""

    template_kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.dji.com/wpmz/1.0.2">\n'
        "  <Document>\n"
        f"    <name>{safe_mission_id}</name>\n"
        "    <wpml:author>SkyCrew</wpml:author>\n"
        f"    <wpml:createTime>{now_ms}</wpml:createTime>\n"
        f"    <wpml:updateTime>{now_ms}</wpml:updateTime>\n"
        f"{mission_cfg_xml}\n"
        "    <Folder>\n"
        "      <wpml:templateType>waypoint</wpml:templateType>\n"
        "      <wpml:templateId>0</wpml:templateId>\n"
        "      <wpml:waylineCoordinateSysParam>\n"
        "        <wpml:coordinateMode>WGS84</wpml:coordinateMode>\n"
        "        <wpml:heightMode>relativeToStartPoint</wpml:heightMode>\n"
        "      </wpml:waylineCoordinateSysParam>\n"
        f"      <wpml:autoFlightSpeed>{effective_cruise:.2f}</wpml:autoFlightSpeed>\n"
        f"      <wpml:globalHeight>{default_alt:.2f}</wpml:globalHeight>\n"
        "      <wpml:gimbalPitchMode>usePointSetting</wpml:gimbalPitchMode>"
        f"{template_pm_block}\n"
        "    </Folder>\n"
        "  </Document>\n"
        "</kml>\n"
    )

    waylines_wpml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.dji.com/wpmz/1.0.2">\n'
        "  <Document>\n"
        f"    <name>{safe_mission_id}</name>\n"
        f"{mission_cfg_xml}\n"
        "    <Folder>\n"
        "      <wpml:templateId>0</wpml:templateId>\n"
        "      <wpml:executeHeightMode>relativeToStartPoint</wpml:executeHeightMode>\n"
        "      <wpml:waylineId>0</wpml:waylineId>\n"
        f"      <wpml:distance>{total_distance_m:.2f}</wpml:distance>\n"
        f"      <wpml:duration>{est_duration_s:.2f}</wpml:duration>\n"
        f"      <wpml:autoFlightSpeed>{effective_cruise:.2f}</wpml:autoFlightSpeed>"
        f"{wayline_pm_block}\n"
        "    </Folder>\n"
        "  </Document>\n"
        "</kml>\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("wpmz/template.kml", template_kml.encode("utf-8"))
        zf.writestr("wpmz/waylines.wpml", waylines_wpml.encode("utf-8"))
    return buf.getvalue()
