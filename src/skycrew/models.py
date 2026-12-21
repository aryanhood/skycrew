"""Core Pydantic data models shared across SkyCrew agents."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class GeoPoint(BaseModel):
    """WGS-84 geographic coordinate."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


LatLon = GeoPoint


class Waypoint(GeoPoint):
    """Target 3D mission waypoint relative to home altitude."""

    alt_m: float
    speed_mps: float = Field(default=6.0, gt=0.0, le=25.0)
    action: Literal["TRANSIT", "INSPECT", "HOVER"] = "INSPECT"


class GeofencePolygon(BaseModel):
    """Closed polygon representing an operational boundary or No-Fly Zone."""

    name: str
    vertices: list[GeoPoint] = Field(..., min_length=3)


class AirspaceConfig(BaseModel):
    """Hard operational airspace limits enforced deterministically."""

    site_name: str
    home: GeoPoint
    boundary: GeofencePolygon
    no_fly_zones: list[GeofencePolygon] = Field(default_factory=list)
    max_alt_m: float = Field(default=120.0, gt=0.0)
    high_risk_alt_m: float = Field(default=80.0, gt=0.0)
    min_battery_pct: float = Field(default=30.0, gt=0.0, le=100.0)
    high_risk_battery_pct: float = Field(default=45.0, gt=0.0, le=100.0)
    max_wind_mps: float = Field(default=12.0, gt=0.0)


class TelemetryState(BaseModel):
    """Live or pre-flight aircraft telemetry snapshot."""

    position: GeoPoint
    alt_m: float = 0.0
    battery_pct: float = Field(..., ge=0.0, le=100.0)
    wind_mps: float = Field(default=0.0, ge=0.0)
    gps_fix: bool = True
    link_ok: bool = True
    armed: bool = False


class MissionPlan(BaseModel):
    """Structured plan emitted by the Planner Agent before Safety verification."""

    mission_id: str
    instruction: str
    waypoints: list[Waypoint]
    sop_citations: list[str] = Field(default_factory=list)
    rationale: str = ""


class SafetyCheckItem(BaseModel):
    """Single deterministic check result."""

    rule: str
    passed: bool
    severity: Literal["BLOCK", "HIGH_RISK", "INFO"]
    detail: str


class SafetyDecision(BaseModel):
    """Output of the deterministic Safety Agent (cannot be overridden by LLM)."""

    approved_to_fly: bool
    requires_human_approval: bool
    risk_level: Literal["LOW", "HIGH", "BLOCKED"]
    total_distance_m: float
    min_nfz_clearance_m: float | None = None
    checks: list[SafetyCheckItem] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    high_risk_reasons: list[str] = Field(default_factory=list)
