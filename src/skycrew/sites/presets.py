"""Built-in industrial and simulation site presets for SkyCrew."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from skycrew.models import AirspaceConfig, GeofencePolygon, GeoPoint


class SitePreset(BaseModel):
    """Operational site profile combining metadata, AirspaceConfig, and sample missions."""

    site_id: str = Field(..., min_length=2, max_length=64)
    name: str = Field(..., min_length=2, max_length=120)
    region: str = "Global"
    industry: str = "Autonomous Inspection"
    description: str = ""
    airspace: AirspaceConfig
    sample_instructions: list[str] = Field(default_factory=list)
    is_active: bool = False


def offset_point(origin: GeoPoint, north_m: float, east_m: float) -> GeoPoint:
    """Offset a WGS-84 coordinate by local North/East meters."""
    lat = origin.lat + (north_m / 6_371_000.0) * (180.0 / math.pi)
    lon = origin.lon + (east_m / (6_371_000.0 * math.cos(math.radians(origin.lat)))) * (
        180.0 / math.pi
    )
    return GeoPoint(lat=round(lat, 7), lon=round(lon, 7))


def _box_polygon(name: str, center: GeoPoint, half_lat_m: float, half_lon_m: float) -> GeofencePolygon:
    return GeofencePolygon(
        name=name,
        vertices=[
            offset_point(center, -half_lat_m, -half_lon_m),
            offset_point(center, -half_lat_m, half_lon_m),
            offset_point(center, half_lat_m, half_lon_m),
            offset_point(center, half_lat_m, -half_lon_m),
        ],
    )


def build_default_sites() -> list[SitePreset]:
    """Return built-in SkyCrew simulation & industrial site configurations."""
    zurich_home = GeoPoint(lat=47.3977, lon=8.5456)
    zurich_airspace = AirspaceConfig(
        site_name="PX4 SITL Yard",
        home=zurich_home,
        boundary=_box_polygon("PX4 Operations Yard", zurich_home, 250.0, 250.0),
        no_fly_zones=[
            GeofencePolygon(
                name="South-West Substation NFZ",
                vertices=[
                    offset_point(zurich_home, -160.0, -160.0),
                    offset_point(zurich_home, -160.0, -90.0),
                    offset_point(zurich_home, -90.0, -90.0),
                    offset_point(zurich_home, -90.0, -160.0),
                ],
            )
        ],
        max_alt_m=120.0,
        high_risk_alt_m=80.0,
        min_battery_pct=30.0,
        high_risk_battery_pct=45.0,
        max_wind_mps=12.0,
    )

    rotterdam_home = GeoPoint(lat=51.8830, lon=4.3540)
    rotterdam_airspace = AirspaceConfig(
        site_name="Rotterdam Petrochemical Terminal",
        home=rotterdam_home,
        boundary=_box_polygon("Rotterdam Terminal Perimeter", rotterdam_home, 300.0, 320.0),
        no_fly_zones=[
            GeofencePolygon(
                name="Flare Stack Thermal NFZ",
                vertices=[
                    offset_point(rotterdam_home, 40.0, 50.0),
                    offset_point(rotterdam_home, 40.0, 120.0),
                    offset_point(rotterdam_home, 110.0, 120.0),
                    offset_point(rotterdam_home, 110.0, 50.0),
                ],
            )
        ],
        max_alt_m=120.0,
        high_risk_alt_m=80.0,
        min_battery_pct=30.0,
        high_risk_battery_pct=45.0,
        max_wind_mps=12.0,
    )

    mojave_home = GeoPoint(lat=35.0110, lon=-117.9810)
    mojave_airspace = AirspaceConfig(
        site_name="Mojave Utility Solar Array",
        home=mojave_home,
        boundary=_box_polygon("Mojave Solar Perimeter", mojave_home, 350.0, 350.0),
        no_fly_zones=[
            GeofencePolygon(
                name="High-Voltage Substation NFZ",
                vertices=[
                    offset_point(mojave_home, -130.0, 40.0),
                    offset_point(mojave_home, -130.0, 120.0),
                    offset_point(mojave_home, -50.0, 120.0),
                    offset_point(mojave_home, -50.0, 40.0),
                ],
            )
        ],
        max_alt_m=120.0,
        high_risk_alt_m=80.0,
        min_battery_pct=30.0,
        high_risk_battery_pct=45.0,
        max_wind_mps=12.0,
    )

    singapore_home = GeoPoint(lat=1.2644, lon=103.6350)
    singapore_airspace = AirspaceConfig(
        site_name="Singapore Tuas Port Terminal",
        home=singapore_home,
        boundary=_box_polygon("Tuas Port Berth Perimeter", singapore_home, 280.0, 320.0),
        no_fly_zones=[
            GeofencePolygon(
                name="Crane Corridor NFZ",
                vertices=[
                    offset_point(singapore_home, 50.0, -140.0),
                    offset_point(singapore_home, 50.0, -50.0),
                    offset_point(singapore_home, 130.0, -50.0),
                    offset_point(singapore_home, 130.0, -140.0),
                ],
            )
        ],
        max_alt_m=120.0,
        high_risk_alt_m=80.0,
        min_battery_pct=30.0,
        high_risk_battery_pct=45.0,
        max_wind_mps=12.0,
    )

    return [
        SitePreset(
            site_id="px4_sitl_yard",
            name="PX4 SITL Yard",
            region="Europe · Zurich",
            industry="PX4 Simulation Range",
            description="Default 500x500 m PX4 SITL operations yard with South-West Substation NFZ.",
            airspace=zurich_airspace,
            sample_instructions=[
                "Fly a 1-waypoint inspection 30m north at 35m altitude and return home.",
                "Fly a high-altitude inspection 30m north at 85m altitude and return home.",
                "Fly to 200m altitude over the north gate.",
            ],
            is_active=True,
        ),
        SitePreset(
            site_id="rotterdam_refinery",
            name="Rotterdam Petrochemical Terminal",
            region="Europe · Netherlands",
            industry="Oil & Gas Refining",
            description="Coastal refinery & tank farm with a live hydrocarbon Flare Stack Thermal NFZ.",
            airspace=rotterdam_airspace,
            sample_instructions=[
                "Inspect the north tank manifold 60m north-west at 40m altitude and return home.",
                "Inspect the east berth perimeter 90m east at 85m altitude and return home.",
            ],
            is_active=False,
        ),
        SitePreset(
            site_id="mojave_solar",
            name="Mojave Utility Solar Array",
            region="North America · California",
            industry="Utility Solar PV",
            description="Desert solar inverter blocks with a High-Voltage Substation exclusion zone.",
            airspace=mojave_airspace,
            sample_instructions=[
                "Fly thermal row inspection 80m north at 35m altitude and return home.",
                "Perform high-elevation overview 100m west at 90m altitude and return home.",
            ],
            is_active=False,
        ),
        SitePreset(
            site_id="singapore_port",
            name="Singapore Tuas Port Terminal",
            region="APAC · Singapore",
            industry="Maritime Logistics",
            description="Automated container terminal patrol range with Crane Corridor NFZ.",
            airspace=singapore_airspace,
            sample_instructions=[
                "Inspect berth quay wall 70m east at 30m altitude and return home.",
                "Conduct high-altitude yard sweep 90m south at 85m altitude and return home.",
            ],
            is_active=False,
        ),
    ]
