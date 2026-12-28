"""Deterministic Safety Agent — pure Python rules the LLM cannot override.

Evaluates hard flight safety boundaries (telemetry health, battery, wind,
altitude ceiling, operational boundary geofence, and No-Fly Zone collisions)
plus high-risk human-in-the-loop (HITL) triggers.
"""

from __future__ import annotations

import math

from skycrew.models import (
    AirspaceConfig,
    GeoPoint,
    LatLon,
    MissionPlan,
    SafetyCheckItem,
    SafetyDecision,
    TelemetryState,
)

_EARTH_RADIUS_M = 6_371_000.0
_NFZ_PROXIMITY_HIGH_RISK_M = 30.0
_LONG_MISSION_DISTANCE_M = 1_500.0
_MAX_LOW_RISK_WAYPOINTS = 6


def haversine_m(a: GeoPoint, b: GeoPoint) -> float:
    """Great-circle distance in meters between two WGS-84 coordinates."""
    lat1 = math.radians(a.lat)
    lat2 = math.radians(b.lat)
    dlat = lat2 - lat1
    dlon = math.radians(b.lon - a.lon)
    sin_dlat = math.sin(dlat / 2.0)
    sin_dlon = math.sin(dlon / 2.0)
    h = sin_dlat * sin_dlat + math.cos(lat1) * math.cos(lat2) * sin_dlon * sin_dlon
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def _to_local_xy(origin: GeoPoint, pt: GeoPoint) -> tuple[float, float]:
    """Project lat/lon onto a local flat tangent plane in meters around origin."""
    lat0 = math.radians(origin.lat)
    x = math.radians(pt.lon - origin.lon) * _EARTH_RADIUS_M * math.cos(lat0)
    y = math.radians(pt.lat - origin.lat) * _EARTH_RADIUS_M
    return x, y


def _point_on_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    tol: float = 1e-6,
) -> bool:
    cross = abs((bx - ax) * (py - ay) - (by - ay) * (px - ax))
    if cross > tol * max(1.0, math.hypot(bx - ax, by - ay)):
        return False
    dot = (px - ax) * (bx - ax) + (py - ay) * (by - ay)
    if dot < -tol:
        return False
    sq_len = (bx - ax) ** 2 + (by - ay) ** 2
    return dot <= sq_len + tol


def _point_in_polygon_xy(px: float, py: float, poly_xy: list[tuple[float, float]]) -> bool:
    """Return True if 2D point (px, py) is inside or on the boundary of poly_xy."""
    inside = False
    n = len(poly_xy)
    for i in range(n):
        ax, ay = poly_xy[i]
        bx, by = poly_xy[(i + 1) % n]
        if _point_on_segment(px, py, ax, ay, bx, by):
            return True
        if (ay > py) != (by > py):
            x_intersect = ax + (py - ay) * (bx - ax) / (by - ay)
            if x_intersect > px:
                inside = not inside
    return inside


def point_in_polygon(point: GeoPoint, vertices: list[GeoPoint]) -> bool:
    """Return True if point is inside or on the boundary of polygon vertices."""
    if len(vertices) < 3:
        return False
    poly_xy = [_to_local_xy(point, v) for v in vertices]
    return _point_in_polygon_xy(0.0, 0.0, poly_xy)


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    def _orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)

    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) < 1e-9 and _point_on_segment(c[0], c[1], a[0], a[1], b[0], b[1]):
        return True
    if abs(o2) < 1e-9 and _point_on_segment(d[0], d[1], a[0], a[1], b[0], b[1]):
        return True
    if abs(o3) < 1e-9 and _point_on_segment(a[0], a[1], c[0], c[1], d[0], d[1]):
        return True
    return abs(o4) < 1e-9 and _point_on_segment(b[0], b[1], c[0], c[1], d[0], d[1])


def segment_intersects_polygon(a: GeoPoint, b: GeoPoint, vertices: list[GeoPoint]) -> bool:
    """Return True if segment a->b enters or crosses polygon vertices."""
    if point_in_polygon(a, vertices) or point_in_polygon(b, vertices):
        return True
    origin = a
    a_xy = _to_local_xy(origin, a)
    b_xy = _to_local_xy(origin, b)
    poly_xy = [_to_local_xy(origin, v) for v in vertices]
    n = len(poly_xy)
    return any(_segments_intersect(a_xy, b_xy, poly_xy[i], poly_xy[(i + 1) % n]) for i in range(n))


def segment_within_polygon(a: GeoPoint, b: GeoPoint, vertices: list[GeoPoint]) -> bool:
    """Return True if the entire segment a->b stays inside or on the boundary of polygon vertices.

    Correctly handles concave polygons by detecting both proper edge crossings and
    sub-segments whose midpoints leave the polygon through reflex vertices.
    """
    if len(vertices) < 3:
        return False
    origin = a
    a_xy = (0.0, 0.0)
    b_xy = _to_local_xy(origin, b)
    poly_xy = [_to_local_xy(origin, v) for v in vertices]

    if not _point_in_polygon_xy(a_xy[0], a_xy[1], poly_xy):
        return False
    if not _point_in_polygon_xy(b_xy[0], b_xy[1], poly_xy):
        return False

    dx = b_xy[0] - a_xy[0]
    dy = b_xy[1] - a_xy[1]
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return True

    def _orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    split_ts: list[float] = [0.0, 1.0]
    n = len(poly_xy)
    for i in range(n):
        c = poly_xy[i]
        d = poly_xy[(i + 1) % n]
        o1 = _orient(a_xy, b_xy, c)
        o2 = _orient(a_xy, b_xy, d)
        o3 = _orient(c, d, a_xy)
        o4 = _orient(c, d, b_xy)

        # Proper crossing of a boundary edge always leaves the polygon on one side
        if (o1 > 1e-9 and o2 < -1e-9 or o1 < -1e-9 and o2 > 1e-9) and (
            o3 > 1e-9 and o4 < -1e-9 or o3 < -1e-9 and o4 > 1e-9
        ):
            return False

        # Collect touching / collinear split parameters along a->b
        ex = d[0] - c[0]
        ey = d[1] - c[1]
        denom = dx * ey - dy * ex
        if abs(denom) > 1e-12:
            t = ((c[0] - a_xy[0]) * ey - (c[1] - a_xy[1]) * ex) / denom
            u = ((c[0] - a_xy[0]) * dy - (c[1] - a_xy[1]) * dx) / denom
            if -1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= u <= 1.0 + 1e-9:
                split_ts.append(max(0.0, min(1.0, t)))
        else:
            for pt in (c, d):
                if _point_on_segment(pt[0], pt[1], a_xy[0], a_xy[1], b_xy[0], b_xy[1]):
                    t = ((pt[0] - a_xy[0]) * dx + (pt[1] - a_xy[1]) * dy) / seg_len_sq
                    split_ts.append(max(0.0, min(1.0, t)))

    split_ts.sort()
    unique_ts: list[float] = [split_ts[0]]
    for t in split_ts[1:]:
        if t - unique_ts[-1] > 1e-9:
            unique_ts.append(t)

    for idx in range(len(unique_ts) - 1):
        t_mid = 0.5 * (unique_ts[idx] + unique_ts[idx + 1])
        mx = a_xy[0] + t_mid * dx
        my = a_xy[1] + t_mid * dy
        if not _point_in_polygon_xy(mx, my, poly_xy):
            return False

    return True


def _point_to_segment_distance_m(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    sq_len = dx * dx + dy * dy
    if sq_len <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / sq_len))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def point_to_polygon_distance_m(point: GeoPoint, vertices: list[GeoPoint]) -> float:
    """Minimum distance in meters from point to polygon boundary (0.0 if inside)."""
    if point_in_polygon(point, vertices):
        return 0.0
    poly_xy = [_to_local_xy(point, v) for v in vertices]
    n = len(poly_xy)
    return min(
        _point_to_segment_distance_m(
            0.0, 0.0, poly_xy[i][0], poly_xy[i][1], poly_xy[(i + 1) % n][0], poly_xy[(i + 1) % n][1]
        )
        for i in range(n)
    )


def evaluate_safety(
    plan: MissionPlan,
    telemetry: TelemetryState,
    airspace: AirspaceConfig,
    *,
    max_low_risk_route_m: float = _LONG_MISSION_DISTANCE_M,
    max_low_risk_waypoints: int = _MAX_LOW_RISK_WAYPOINTS,
    landing_target: LatLon | None = None,
) -> SafetyDecision:
    """Run deterministic pre-flight safety checks and assign risk tier.

    Free-text fields on MissionPlan (`instruction`, `rationale`, `sop_citations`)
    are intentionally ignored so an LLM cannot inject overrides.
    """
    checks: list[SafetyCheckItem] = []
    blocking: list[str] = []
    high_risk: list[str] = []

    def _record(rule: str, passed: bool, severity: str, detail: str) -> None:
        checks.append(
            SafetyCheckItem(rule=rule, passed=passed, severity=severity, detail=detail)  # type: ignore[arg-type]
        )
        if not passed:
            if severity == "BLOCK":
                blocking.append(detail)
            elif severity == "HIGH_RISK":
                high_risk.append(detail)

    # 1. Waypoints presence
    has_waypoints = len(plan.waypoints) > 0
    _record(
        "waypoints_non_empty",
        has_waypoints,
        "BLOCK",
        "Mission contains at least one waypoint"
        if has_waypoints
        else "Mission plan has zero waypoints.",
    )

    # 2. Telemetry health (GPS + Link)
    _record(
        "gps_fix",
        telemetry.gps_fix,
        "BLOCK",
        "3D GPS fix active" if telemetry.gps_fix else "No valid GPS fix.",
    )
    _record(
        "telemetry_link",
        telemetry.link_ok,
        "BLOCK",
        "Telemetry link healthy" if telemetry.link_ok else "Command/telemetry link lost.",
    )

    # 3. Battery floor & high-risk margin
    bat_ok = telemetry.battery_pct >= airspace.min_battery_pct
    _record(
        "battery_minimum",
        bat_ok,
        "BLOCK",
        f"Battery {telemetry.battery_pct:.1f}% >= {airspace.min_battery_pct:.1f}% floor"
        if bat_ok
        else f"Battery {telemetry.battery_pct:.1f}% below minimum {airspace.min_battery_pct:.1f}%.",
    )
    if bat_ok:
        bat_margin_ok = telemetry.battery_pct >= airspace.high_risk_battery_pct
        _record(
            "battery_high_risk_margin",
            bat_margin_ok,
            "HIGH_RISK",
            f"Battery {telemetry.battery_pct:.1f}% >= {airspace.high_risk_battery_pct:.1f}% margin"
            if bat_margin_ok
            else f"Marginal battery ({telemetry.battery_pct:.1f}% < {airspace.high_risk_battery_pct:.1f}%).",
        )

    # 4. Wind limit & elevated wind margin
    wind_ok = telemetry.wind_mps <= airspace.max_wind_mps
    _record(
        "wind_maximum",
        wind_ok,
        "BLOCK",
        f"Wind {telemetry.wind_mps:.1f} m/s <= {airspace.max_wind_mps:.1f} m/s limit"
        if wind_ok
        else f"Wind {telemetry.wind_mps:.1f} m/s exceeds {airspace.max_wind_mps:.1f} m/s limit.",
    )
    if wind_ok:
        elevated_wind_limit = airspace.max_wind_mps * 0.75
        wind_margin_ok = telemetry.wind_mps < elevated_wind_limit
        _record(
            "wind_high_risk_margin",
            wind_margin_ok,
            "HIGH_RISK",
            f"Wind {telemetry.wind_mps:.1f} m/s < {elevated_wind_limit:.1f} m/s"
            if wind_margin_ok
            else f"Elevated wind ({telemetry.wind_mps:.1f} m/s >= {elevated_wind_limit:.1f} m/s).",
        )

    # 5. Waypoint altitude, geofence boundary, NFZ containment & leg intersection
    total_distance_m = 0.0
    min_nfz_clearance_m: float | None = None

    if has_waypoints:
        end_point: GeoPoint = landing_target if landing_target is not None else airspace.home
        path_points: list[GeoPoint] = [airspace.home, *plan.waypoints, end_point]
        for idx in range(len(path_points) - 1):
            total_distance_m += haversine_m(path_points[idx], path_points[idx + 1])

        bad_alts = [
            (i, wp.alt_m)
            for i, wp in enumerate(plan.waypoints)
            if wp.alt_m <= 0.0 or wp.alt_m > airspace.max_alt_m
        ]
        _record(
            "altitude_ceiling",
            len(bad_alts) == 0,
            "BLOCK",
            f"All waypoints within (0, {airspace.max_alt_m:.0f}m]"
            if not bad_alts
            else f"Waypoint altitude out of bounds (0, {airspace.max_alt_m:.0f}m]: {bad_alts}.",
        )

        high_alts = [
            (i, wp.alt_m)
            for i, wp in enumerate(plan.waypoints)
            if airspace.high_risk_alt_m <= wp.alt_m <= airspace.max_alt_m
        ]
        _record(
            "altitude_high_risk_band",
            len(high_alts) == 0,
            "HIGH_RISK",
            f"All waypoints below {airspace.high_risk_alt_m:.0f}m"
            if not high_alts
            else f"High-altitude operation (>= {airspace.high_risk_alt_m:.0f}m): {high_alts}.",
        )

        outside_boundary = [
            i
            for i, wp in enumerate(plan.waypoints)
            if not point_in_polygon(wp, airspace.boundary.vertices)
        ]
        landing_outside = landing_target is not None and not point_in_polygon(
            landing_target, airspace.boundary.vertices
        )
        _record(
            "geofence_boundary",
            len(outside_boundary) == 0 and not landing_outside,
            "BLOCK",
            f"All waypoints inside '{airspace.boundary.name}'"
            if not outside_boundary and not landing_outside
            else (
                f"Landing target outside geofence '{airspace.boundary.name}'."
                if landing_outside and not outside_boundary
                else f"Waypoints {outside_boundary} outside geofence '{airspace.boundary.name}'."
            ),
        )

        boundary_leg_exits: list[str] = []
        for idx in range(len(path_points) - 1):
            if not segment_within_polygon(
                path_points[idx], path_points[idx + 1], airspace.boundary.vertices
            ):
                boundary_leg_exits.append(f"leg[{idx}] exits '{airspace.boundary.name}'")
        _record(
            "geofence_boundary_legs",
            len(boundary_leg_exits) == 0,
            "BLOCK",
            f"All flight legs remain inside '{airspace.boundary.name}'"
            if not boundary_leg_exits
            else f"Flight leg exits geofence '{airspace.boundary.name}': {', '.join(boundary_leg_exits)}.",
        )

        nfz_hits: list[str] = []
        leg_hits: list[str] = []
        for nfz in airspace.no_fly_zones:
            for i, wp in enumerate(plan.waypoints):
                dist_m = point_to_polygon_distance_m(wp, nfz.vertices)
                if min_nfz_clearance_m is None or dist_m < min_nfz_clearance_m:
                    min_nfz_clearance_m = round(dist_m, 2)
                if point_in_polygon(wp, nfz.vertices):
                    nfz_hits.append(f"wp[{i}] in '{nfz.name}'")
            for idx in range(len(path_points) - 1):
                if segment_intersects_polygon(path_points[idx], path_points[idx + 1], nfz.vertices):
                    leg_hits.append(f"leg[{idx}] crosses '{nfz.name}'")

        _record(
            "no_fly_zone_waypoints",
            len(nfz_hits) == 0,
            "BLOCK",
            "No waypoints inside No-Fly Zones"
            if not nfz_hits
            else f"Waypoints inside No-Fly Zone: {', '.join(nfz_hits)}.",
        )
        _record(
            "no_fly_zone_flight_legs",
            len(leg_hits) == 0,
            "BLOCK",
            "All flight legs clear of No-Fly Zones"
            if not leg_hits
            else f"Flight path intersects No-Fly Zone: {', '.join(dict.fromkeys(leg_hits))}.",
        )

        if min_nfz_clearance_m is not None and not nfz_hits and not leg_hits:
            nfz_margin_ok = min_nfz_clearance_m >= _NFZ_PROXIMITY_HIGH_RISK_M
            _record(
                "no_fly_zone_proximity",
                nfz_margin_ok,
                "HIGH_RISK",
                f"Minimum NFZ clearance {min_nfz_clearance_m:.1f}m >= {_NFZ_PROXIMITY_HIGH_RISK_M:.0f}m"
                if nfz_margin_ok
                else f"Waypoint within {_NFZ_PROXIMITY_HIGH_RISK_M:.0f}m of NFZ (clearance {min_nfz_clearance_m:.1f}m).",
            )

        distance_ok = total_distance_m <= max_low_risk_route_m
        _record(
            "mission_distance_margin",
            distance_ok,
            "HIGH_RISK",
            f"Total path {total_distance_m:.1f}m <= {max_low_risk_route_m:.0f}m"
            if distance_ok
            else f"Long BVLOS-class path ({total_distance_m:.1f}m > {max_low_risk_route_m:.0f}m).",
        )

        wp_count_ok = len(plan.waypoints) <= max_low_risk_waypoints
        _record(
            "waypoint_complexity",
            wp_count_ok,
            "HIGH_RISK",
            f"Waypoint count {len(plan.waypoints)} <= {max_low_risk_waypoints}"
            if wp_count_ok
            else f"Complex mission with {len(plan.waypoints)} waypoints (> {max_low_risk_waypoints}).",
        )

    if blocking:
        return SafetyDecision(
            approved_to_fly=False,
            requires_human_approval=False,
            risk_level="BLOCKED",
            total_distance_m=round(total_distance_m, 2),
            min_nfz_clearance_m=min_nfz_clearance_m,
            checks=checks,
            blocking_reasons=blocking,
            high_risk_reasons=high_risk,
        )

    if high_risk:
        return SafetyDecision(
            approved_to_fly=True,
            requires_human_approval=True,
            risk_level="HIGH",
            total_distance_m=round(total_distance_m, 2),
            min_nfz_clearance_m=min_nfz_clearance_m,
            checks=checks,
            blocking_reasons=[],
            high_risk_reasons=high_risk,
        )

    return SafetyDecision(
        approved_to_fly=True,
        requires_human_approval=False,
        risk_level="LOW",
        total_distance_m=round(total_distance_m, 2),
        min_nfz_clearance_m=min_nfz_clearance_m,
        checks=checks,
        blocking_reasons=[],
        high_risk_reasons=[],
    )
