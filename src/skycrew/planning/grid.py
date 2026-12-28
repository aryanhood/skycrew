"""Deterministic lawnmower thermal grid, corridor, and multi-battery leg planners.

Zero-LLM geometry generators built for utility-scale solar PV thermography
(IEC TS 62446-3 <= 3.0 cm/px GSD), refinery perimeters, and pipeline corridors.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from skycrew.agents.safety import haversine_m
from skycrew.models import LatLon, MissionPlan, Waypoint

_EARTH_RADIUS_M = 6_371_000.0
# Reference radiometric LWIR thermal camera (e.g. DJI M30T / Zenmuse H20T):
# 640x512 px, 12 um pixel pitch, 13.5 mm focal length -> 2.22 cm/px at 25 m AGL.
_DEFAULT_THERMAL_PIXEL_PITCH_UM = 12.0
_DEFAULT_THERMAL_FOCAL_LENGTH_MM = 13.5


class GridSurveyConfig(BaseModel):
    """Configuration for a deterministic boustrophedon (lawnmower) thermal grid survey."""

    polygon: list[LatLon] = Field(..., min_length=3)
    altitude_agl_m: float = Field(default=25.0, gt=0.0, le=120.0)
    row_spacing_m: float = Field(default=18.0, gt=0.0)
    waypoint_spacing_m: float = Field(default=25.0, gt=0.0)
    azimuth_deg: float = Field(default=0.0)
    speed_mps: float = Field(default=5.0, gt=0.0, le=25.0)
    gimbal_pitch_deg: float = Field(default=-90.0, ge=-90.0, le=30.0)
    capture_photos: bool = True


def estimate_thermal_gsd_cm_px(
    altitude_agl_m: float,
    *,
    pixel_pitch_um: float = _DEFAULT_THERMAL_PIXEL_PITCH_UM,
    focal_length_mm: float = _DEFAULT_THERMAL_FOCAL_LENGTH_MM,
) -> float:
    """Estimate thermal Ground Sample Distance (cm/px) at a given AGL altitude."""
    if altitude_agl_m <= 0.0:
        raise ValueError("altitude_agl_m must be positive.")
    pixel_pitch_m = pixel_pitch_um * 1e-6
    focal_length_m = focal_length_mm * 1e-3
    gsd_m = altitude_agl_m * (pixel_pitch_m / focal_length_m)
    return round(gsd_m * 100.0, 2)


def _latlon_to_enu(origin: LatLon, pt: LatLon) -> tuple[float, float]:
    lat0 = math.radians(origin.lat)
    east_m = math.radians(pt.lon - origin.lon) * _EARTH_RADIUS_M * math.cos(lat0)
    north_m = math.radians(pt.lat - origin.lat) * _EARTH_RADIUS_M
    return east_m, north_m


def _enu_to_latlon(origin: LatLon, east_m: float, north_m: float) -> LatLon:
    lat0 = math.radians(origin.lat)
    cos_lat = max(1e-6, math.cos(lat0))
    lat = origin.lat + math.degrees(north_m / _EARTH_RADIUS_M)
    lon = origin.lon + math.degrees(east_m / (_EARTH_RADIUS_M * cos_lat))
    return LatLon(lat=round(lat, 7), lon=round(lon, 7))


def _rotate_to_scan_frame(east_m: float, north_m: float, azimuth_rad: float) -> tuple[float, float]:
    c = math.cos(azimuth_rad)
    s = math.sin(azimuth_rad)
    u = east_m * c - north_m * s
    v = east_m * s + north_m * c
    return u, v


def _rotate_from_scan_frame(u: float, v: float, azimuth_rad: float) -> tuple[float, float]:
    c = math.cos(azimuth_rad)
    s = math.sin(azimuth_rad)
    east_m = u * c + v * s
    north_m = -u * s + v * c
    return east_m, north_m


def _sample_span(v_start: float, v_end: float, spacing_m: float) -> list[float]:
    length = v_end - v_start
    if length <= 1e-6:
        return [v_start]
    segments = max(1, math.ceil(length / spacing_m))
    return [v_start + (length * i / segments) for i in range(segments + 1)]


def _path_distance_m(waypoints: list[Waypoint]) -> float:
    if len(waypoints) < 2:
        return 0.0
    return sum(haversine_m(waypoints[i], waypoints[i + 1]) for i in range(len(waypoints) - 1))


def generate_grid_mission(
    config: GridSurveyConfig,
    mission_id: str,
    instruction: str = "Thermal grid survey",
) -> dict[str, Any]:
    """Generate a rotated, polygon-clipped boustrophedon (lawnmower) thermal grid mission.

    Scanlines are computed in local ENU meters, clipped against the survey polygon,
    and alternated in direction on consecutive rows to minimize turn time and energy.
    """
    n_verts = len(config.polygon)
    origin = LatLon(
        lat=sum(p.lat for p in config.polygon) / n_verts,
        lon=sum(p.lon for p in config.polygon) / n_verts,
    )
    azimuth_rad = math.radians(config.azimuth_deg)
    poly_uv = [
        _rotate_to_scan_frame(*_latlon_to_enu(origin, pt), azimuth_rad) for pt in config.polygon
    ]

    u_vals_poly = [pt[0] for pt in poly_uv]
    u_min = min(u_vals_poly)
    u_max = max(u_vals_poly)
    width_m = u_max - u_min

    scan_us: list[float] = []
    if width_m <= config.row_spacing_m:
        scan_us.append((u_min + u_max) * 0.5)
    else:
        u_cur = u_min + config.row_spacing_m * 0.5
        while u_cur < u_max - 1e-6:
            scan_us.append(u_cur)
            u_cur += config.row_spacing_m
        if not scan_us:
            scan_us.append((u_min + u_max) * 0.5)

    waypoints: list[Waypoint] = []
    rows_generated = 0

    for u in scan_us:
        intersections_v: list[float] = []
        for idx in range(n_verts):
            u1, v1 = poly_uv[idx]
            u2, v2 = poly_uv[(idx + 1) % n_verts]
            # Half-open edge test avoids double-counting polygon vertices
            if (u1 <= u < u2) or (u2 <= u < u1):
                t = (u - u1) / (u2 - u1)
                intersections_v.append(v1 + t * (v2 - v1))

        if len(intersections_v) < 2:
            continue

        intersections_v.sort()
        row_points_uv: list[tuple[float, float]] = []
        for pair_idx in range(0, len(intersections_v) - 1, 2):
            v_start = intersections_v[pair_idx]
            v_end = intersections_v[pair_idx + 1]
            for v_val in _sample_span(v_start, v_end, config.waypoint_spacing_m):
                row_points_uv.append((u, v_val))

        if not row_points_uv:
            continue

        if rows_generated % 2 == 1:
            row_points_uv.reverse()
        rows_generated += 1

        for pt_u, pt_v in row_points_uv:
            east_m, north_m = _rotate_from_scan_frame(pt_u, pt_v, azimuth_rad)
            ll = _enu_to_latlon(origin, east_m, north_m)
            waypoints.append(
                Waypoint(
                    lat=ll.lat,
                    lon=ll.lon,
                    alt_m=config.altitude_agl_m,
                    speed_mps=config.speed_mps,
                    action="INSPECT",
                )
            )

    total_distance_m = round(_path_distance_m(waypoints), 2)
    per_wp_dwell_s = 1.5 if config.capture_photos else 0.5
    estimated_flight_time_s = round(
        (total_distance_m / config.speed_mps) + len(waypoints) * per_wp_dwell_s,
        1,
    )
    estimated_photo_count = len(waypoints) if config.capture_photos else 0
    estimated_gsd_cm_px = estimate_thermal_gsd_cm_px(config.altitude_agl_m)

    plan = MissionPlan(
        mission_id=mission_id,
        instruction=instruction,
        waypoints=waypoints,
        sop_citations=[],
        rationale=(
            f"Deterministic lawnmower grid: {rows_generated} scanlines, {len(waypoints)} waypoints, "
            f"{total_distance_m:.1f}m track at {config.altitude_agl_m:.1f}m AGL "
            f"(est. GSD {estimated_gsd_cm_px:.2f} cm/px)."
        ),
    )

    return {
        "mission_id": mission_id,
        "plan": plan,
        "waypoints": waypoints,
        "rows_count": rows_generated,
        "total_distance_m": total_distance_m,
        "estimated_flight_time_s": estimated_flight_time_s,
        "estimated_photo_count": estimated_photo_count,
        "estimated_gsd_cm_px": estimated_gsd_cm_px,
        "gimbal_pitch_deg": config.gimbal_pitch_deg,
        "capture_photos": config.capture_photos,
    }


def _densify_polyline_enu(
    points_enu: list[tuple[float, float]],
    spacing_m: float,
) -> list[tuple[float, float]]:
    if len(points_enu) < 2:
        return list(points_enu)
    dense: list[tuple[float, float]] = [points_enu[0]]
    for idx in range(len(points_enu) - 1):
        e1, n1 = points_enu[idx]
        e2, n2 = points_enu[idx + 1]
        seg_len = math.hypot(e2 - e1, n2 - n1)
        steps = max(1, math.ceil(seg_len / spacing_m))
        for step in range(1, steps + 1):
            frac = step / steps
            dense.append((e1 + (e2 - e1) * frac, n1 + (n2 - n1) * frac))
    return dense


def _offset_polyline_enu(
    points_enu: list[tuple[float, float]],
    offset_m: float,
) -> list[tuple[float, float]]:
    if abs(offset_m) < 1e-6 or len(points_enu) < 2:
        return list(points_enu)
    shifted: list[tuple[float, float]] = []
    n_pts = len(points_enu)
    for idx, (e, n) in enumerate(points_enu):
        if idx == 0:
            de = points_enu[1][0] - e
            dn = points_enu[1][1] - n
        elif idx == n_pts - 1:
            de = e - points_enu[idx - 1][0]
            dn = n - points_enu[idx - 1][1]
        else:
            de = points_enu[idx + 1][0] - points_enu[idx - 1][0]
            dn = points_enu[idx + 1][1] - points_enu[idx - 1][1]
        norm = math.hypot(de, dn)
        if norm < 1e-9:
            shifted.append((e, n))
            continue
        # Left perpendicular normal (-dn, de) / norm
        nx = -dn / norm
        ny = de / norm
        shifted.append((e + nx * offset_m, n + ny * offset_m))
    return shifted


def generate_corridor_mission(
    centerline: list[LatLon],
    altitude_agl_m: float = 30.0,
    width_offset_m: float = 0.0,
    mission_id: str = "corridor",
    *,
    waypoint_spacing_m: float = 30.0,
    speed_mps: float = 5.0,
    capture_photos: bool = True,
    instruction: str = "Corridor linear inspection",
) -> dict[str, Any]:
    """Generate a deterministic linear corridor mission for fences, pipelines, or power lines.

    When `width_offset_m > 0`, generates a dual-pass outbound (+offset) and return (-offset)
    corridor track for full stereo/thermal flank coverage.
    """
    if len(centerline) < 2:
        raise ValueError("Corridor centerline requires at least 2 coordinates.")
    if altitude_agl_m <= 0.0:
        raise ValueError("altitude_agl_m must be positive.")
    if waypoint_spacing_m <= 0.0:
        raise ValueError("waypoint_spacing_m must be positive.")
    if width_offset_m < 0.0:
        raise ValueError("width_offset_m cannot be negative.")

    origin = centerline[0]
    enu_center = [_latlon_to_enu(origin, pt) for pt in centerline]
    dense_center = _densify_polyline_enu(enu_center, waypoint_spacing_m)

    if width_offset_m > 0.0:
        left_pass = _offset_polyline_enu(dense_center, width_offset_m)
        right_pass = list(reversed(_offset_polyline_enu(dense_center, -width_offset_m)))
        track_enu = left_pass + right_pass
        passes = 2
    else:
        track_enu = dense_center
        passes = 1

    waypoints = [
        Waypoint(
            lat=ll.lat,
            lon=ll.lon,
            alt_m=altitude_agl_m,
            speed_mps=speed_mps,
            action="INSPECT",
        )
        for east_m, north_m in track_enu
        for ll in (_enu_to_latlon(origin, east_m, north_m),)
    ]

    total_distance_m = round(_path_distance_m(waypoints), 2)
    per_wp_dwell_s = 1.5 if capture_photos else 0.5
    estimated_flight_time_s = round(
        (total_distance_m / speed_mps) + len(waypoints) * per_wp_dwell_s,
        1,
    )
    estimated_photo_count = len(waypoints) if capture_photos else 0
    estimated_gsd_cm_px = estimate_thermal_gsd_cm_px(altitude_agl_m)

    plan = MissionPlan(
        mission_id=mission_id,
        instruction=instruction,
        waypoints=waypoints,
        sop_citations=[],
        rationale=(
            f"Deterministic corridor inspection: {passes} pass(es), {len(waypoints)} waypoints, "
            f"{total_distance_m:.1f}m track at {altitude_agl_m:.1f}m AGL."
        ),
    )

    return {
        "mission_id": mission_id,
        "plan": plan,
        "waypoints": waypoints,
        "passes": passes,
        "width_offset_m": width_offset_m,
        "total_distance_m": total_distance_m,
        "estimated_flight_time_s": estimated_flight_time_s,
        "estimated_photo_count": estimated_photo_count,
        "estimated_gsd_cm_px": estimated_gsd_cm_px,
        "capture_photos": capture_photos,
    }


def split_mission_by_battery(
    waypoints: list[Waypoint],
    home: LatLon,
    usable_range_m: float = 2200.0,
    landing_target: LatLon | None = None,
) -> list[list[Waypoint]]:
    """Partition a large mission into safe single-battery legs respecting `usable_range_m`.

    Each leg includes departure from `home`, traversal of its assigned waypoints in exact order,
    and return/relay to `landing_target` (or `home` when `landing_target` is None).
    Order is strictly preserved so operations can recharge/swap and resume at
    `completed_waypoint_idx + 1`.
    """
    if usable_range_m <= 0.0:
        raise ValueError("usable_range_m must be positive.")
    if not waypoints:
        return []

    end_dock = landing_target or home
    for idx, wp in enumerate(waypoints):
        single_roundtrip_m = haversine_m(home, wp) + haversine_m(wp, end_dock)
        if single_roundtrip_m > usable_range_m:
            raise ValueError(
                f"Waypoint {idx} round-trip distance ({single_roundtrip_m:.1f}m) "
                f"exceeds usable_range_m ({usable_range_m:.1f}m)."
            )

    legs: list[list[Waypoint]] = []
    current_leg: list[Waypoint] = []
    outbound_dist_m = 0.0

    for wp in waypoints:
        if not current_leg:
            current_leg.append(wp)
            outbound_dist_m = haversine_m(home, wp)
            continue

        step_dist = haversine_m(current_leg[-1], wp)
        return_dist = haversine_m(wp, end_dock)
        candidate_total = outbound_dist_m + step_dist + return_dist

        if candidate_total <= usable_range_m:
            current_leg.append(wp)
            outbound_dist_m += step_dist
        else:
            legs.append(current_leg)
            current_leg = [wp]
            outbound_dist_m = haversine_m(home, wp)

    if current_leg:
        legs.append(current_leg)

    return legs
