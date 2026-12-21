import type { AirspaceConfig, GeoPoint, SafetyDecision, Waypoint } from "../types";

interface AirspaceMapProps {
  airspace: AirspaceConfig | null;
  waypoints?: Waypoint[];
  safety?: SafetyDecision | null;
}

export function AirspaceMap({ airspace, waypoints = [], safety }: AirspaceMapProps) {
  if (!airspace) {
    return (
      <div className="map-empty">
        <p>Select or unlock a site to render airspace geometry.</p>
      </div>
    );
  }

  const allPoints: GeoPoint[] = [
    airspace.home,
    ...airspace.boundary.vertices,
    ...airspace.no_fly_zones.flatMap((z) => z.vertices),
    ...waypoints,
  ];

  const lats = allPoints.map((p) => p.lat);
  const lons = allPoints.map((p) => p.lon);
  const minLat = Math.min(...lats);
  const maxLat = Math.max(...lats);
  const minLon = Math.min(...lons);
  const maxLon = Math.max(...lons);

  const cosLat = Math.max(0.2, Math.cos((airspace.home.lat * Math.PI) / 180));
  const latSpan = Math.max(0.001, maxLat - minLat);
  const lonSpan = Math.max(0.001, (maxLon - minLon) * cosLat);
  const padLat = latSpan * 0.14;
  const padLon = (lonSpan / cosLat) * 0.14;

  const boxMinLat = minLat - padLat;
  const boxMaxLat = maxLat + padLat;
  const boxMinLon = minLon - padLon;
  const boxMaxLon = maxLon + padLon;

  const width = 640;
  const height = 420;

  const proj = (pt: GeoPoint): [number, number] => {
    const x = ((pt.lon - boxMinLon) / Math.max(1e-7, boxMaxLon - boxMinLon)) * width;
    const y = (1 - (pt.lat - boxMinLat) / Math.max(1e-7, boxMaxLat - boxMinLat)) * height;
    return [Number(x.toFixed(1)), Number(y.toFixed(1))];
  };

  const toPointsAttr = (pts: GeoPoint[]) => pts.map((p) => proj(p).join(",")).join(" ");

  const [hx, hy] = proj(airspace.home);
  const routePts: GeoPoint[] =
    waypoints.length > 0 ? [airspace.home, ...waypoints, airspace.home] : [];

  const routeColor =
    safety?.risk_level === "BLOCKED"
      ? "var(--danger)"
      : safety?.risk_level === "HIGH"
        ? "var(--warn)"
        : "var(--accent)";

  return (
    <div className="airspace-map-wrap">
      <div className="map-overlay-top">
        <span className="pill pill-neutral">{airspace.site_name}</span>
        <span className="pill pill-neutral">
          Max {airspace.max_alt_m}m · HITL &gt;{airspace.high_risk_alt_m}m
        </span>
        {safety && (
          <span
            className={`pill ${
              safety.risk_level === "BLOCKED"
                ? "pill-danger"
                : safety.risk_level === "HIGH"
                  ? "pill-warn"
                  : "pill-ok"
            }`}
          >
            {safety.risk_level} · {safety.total_distance_m.toFixed(0)}m
            {safety.min_nfz_clearance_m != null
              ? ` · NFZ ${safety.min_nfz_clearance_m.toFixed(0)}m`
              : ""}
          </span>
        )}
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="airspace-svg"
        role="img"
        aria-label={`Airspace map for ${airspace.site_name}`}
      >
        <defs>
          <pattern
            id="nfz-hatch"
            width="10"
            height="10"
            patternTransform="rotate(45 0 0)"
            patternUnits="userSpaceOnUse"
          >
            <line x1="0" y1="0" x2="0" y2="10" stroke="rgba(239,68,68,0.45)" strokeWidth="2" />
          </pattern>
          <pattern id="grid-bg" width="32" height="32" patternUnits="userSpaceOnUse">
            <path
              d="M 32 0 L 0 0 0 32"
              fill="none"
              stroke="var(--map-grid)"
              strokeWidth="1"
            />
          </pattern>
        </defs>

        <rect width={width} height={height} fill="url(#grid-bg)" />

        {/* Operational Boundary */}
        <polygon
          points={toPointsAttr(airspace.boundary.vertices)}
          fill="rgba(37, 99, 235, 0.06)"
          stroke="var(--accent)"
          strokeWidth="2"
          strokeDasharray="6 4"
        />

        {/* No-Fly Zones */}
        {airspace.no_fly_zones.map((nfz) => {
          const coords = nfz.vertices.map(proj);
          const cx = coords.reduce((acc, [x]) => acc + x, 0) / Math.max(1, coords.length);
          const cy = coords.reduce((acc, [, y]) => acc + y, 0) / Math.max(1, coords.length);
          return (
            <g key={nfz.name}>
              <polygon
                points={toPointsAttr(nfz.vertices)}
                fill="url(#nfz-hatch)"
                stroke="var(--danger)"
                strokeWidth="2"
              />
              <text x={cx} y={cy} textAnchor="middle" className="map-nfz-label">
                NFZ: {nfz.name}
              </text>
            </g>
          );
        })}

        {/* Planned Route */}
        {routePts.length > 1 && (
          <polyline
            points={toPointsAttr(routePts)}
            fill="none"
            stroke={routeColor}
            strokeWidth="2.75"
            strokeDasharray={safety?.risk_level === "BLOCKED" ? "5 5" : undefined}
          />
        )}

        {/* Home / Dock */}
        <g transform={`translate(${hx}, ${hy})`}>
          <circle r="8" fill="var(--ok)" stroke="#ffffff" strokeWidth="2" />
          <text x="12" y="4" className="map-home-label">
            HOME / DOCK
          </text>
        </g>

        {/* Waypoints */}
        {waypoints.map((wp, idx) => {
          const [wx, wy] = proj(wp);
          return (
            <g key={`${wp.lat}-${wp.lon}-${idx}`} transform={`translate(${wx}, ${wy})`}>
              <circle r="7" fill={routeColor} stroke="#ffffff" strokeWidth="2" />
              <text x="0" y="3.5" textAnchor="middle" className="map-wp-num">
                {idx + 1}
              </text>
              <text x="11" y="-4" className="map-wp-label">
                WP{idx + 1} · {wp.alt_m.toFixed(0)}m ({wp.action})
              </text>
            </g>
          );
        })}
      </svg>

      <div className="map-legend">
        <span>
          <i className="dot dot-home" /> Home / Dock
        </span>
        <span>
          <i className="dot dot-boundary" /> Geofence Boundary
        </span>
        <span>
          <i className="dot dot-nfz" /> No-Fly Zone
        </span>
        <span>
          <i className="dot dot-wp" /> Planned Waypoints
        </span>
      </div>
    </div>
  );
}
