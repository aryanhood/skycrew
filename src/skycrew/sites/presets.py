"""Built-in industrial and simulation site presets for SkyCrew (Single Source of Truth)."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from skycrew.models import AirspaceConfig, GeofencePolygon, GeoPoint


class DockStation(BaseModel):
    """Surveyed autonomous drone-in-a-box (DiaB) dock pad at a site."""

    dock_id: str
    name: str
    location: GeoPoint
    status: str = "READY"


class NamedAsset(BaseModel):
    """Surveyed industrial asset (solar block, inverter station, tank manifold, fence)."""

    asset_id: str
    name: str
    asset_type: str
    location: GeoPoint
    polygon: list[GeoPoint] = Field(default_factory=list)


class SitePreset(BaseModel):
    """Operational site profile combining metadata, AirspaceConfig, docks, RALP, and sample missions."""

    site_id: str = Field(..., min_length=2, max_length=64)
    name: str = Field(..., min_length=2, max_length=120)
    region: str = "Global"
    industry: str = "Autonomous Inspection"
    description: str = ""
    airspace: AirspaceConfig
    sample_instructions: list[str] = Field(default_factory=list)
    is_active: bool = False
    # V2 rich operational metadata (optional with backward-compatible defaults)
    domain: str = "autonomous_inspection"
    regulator: str = "EASA_OPEN"
    airspace_zone: str = "GREEN"
    regulatory_metadata: dict[str, Any] = Field(default_factory=dict)
    max_route_m: float = Field(default=1500.0, gt=0.0)
    max_waypoints: int = Field(default=6, ge=1)
    docks: list[DockStation] = Field(default_factory=list)
    ralp_pad: GeoPoint | None = None
    named_assets: list[NamedAsset] = Field(default_factory=list)


def offset_point(origin: GeoPoint, north_m: float, east_m: float) -> GeoPoint:
    """Offset a WGS-84 coordinate by local North/East meters."""
    lat = origin.lat + (north_m / 6_371_000.0) * (180.0 / math.pi)
    lon = origin.lon + (east_m / (6_371_000.0 * math.cos(math.radians(origin.lat)))) * (
        180.0 / math.pi
    )
    return GeoPoint(lat=round(lat, 7), lon=round(lon, 7))


def _box_polygon(
    name: str,
    center: GeoPoint,
    half_lat_m: float,
    half_lon_m: float,
) -> GeofencePolygon:
    return GeofencePolygon(
        name=name,
        vertices=[
            offset_point(center, -half_lat_m, -half_lon_m),
            offset_point(center, -half_lat_m, half_lon_m),
            offset_point(center, half_lat_m, half_lon_m),
            offset_point(center, half_lat_m, -half_lon_m),
        ],
    )


def _rect_vertices(
    origin: GeoPoint,
    south_m: float,
    north_m: float,
    west_m: float,
    east_m: float,
) -> list[GeoPoint]:
    return [
        offset_point(origin, south_m, west_m),
        offset_point(origin, south_m, east_m),
        offset_point(origin, north_m, east_m),
        offset_point(origin, north_m, west_m),
    ]


def build_default_sites() -> list[SitePreset]:
    """Return all 5 unified SkyCrew industrial & simulation site presets."""
    # 1. PX4 SITL Test Yard (Zurich) — default active site for SITL & tests
    zurich_home = GeoPoint(lat=47.3977, lon=8.5456)
    zurich_airspace = AirspaceConfig(
        site_name="PX4 SITL Test Yard (Zurich)",
        home=zurich_home,
        boundary=_box_polygon("PX4 Operations Yard", zurich_home, 250.0, 250.0),
        no_fly_zones=[
            GeofencePolygon(
                name="South-West Substation NFZ",
                vertices=_rect_vertices(zurich_home, -160.0, -90.0, -160.0, -90.0),
            )
        ],
        max_alt_m=120.0,
        high_risk_alt_m=80.0,
        min_battery_pct=30.0,
        high_risk_battery_pct=45.0,
        max_wind_mps=12.0,
    )

    # 2. Rotterdam Petrochemical Terminal (EASA SORA / U-Space Specific)
    rotterdam_home = GeoPoint(lat=51.8830, lon=4.3540)
    rotterdam_airspace = AirspaceConfig(
        site_name="Rotterdam Petrochemical Terminal",
        home=rotterdam_home,
        boundary=_box_polygon("Rotterdam Terminal Perimeter", rotterdam_home, 400.0, 420.0),
        no_fly_zones=[
            GeofencePolygon(
                name="East Substation NFZ",
                vertices=_rect_vertices(rotterdam_home, 30.0, 120.0, 140.0, 230.0),
            )
        ],
        max_alt_m=120.0,
        high_risk_alt_m=80.0,
        min_battery_pct=30.0,
        high_risk_battery_pct=45.0,
        max_wind_mps=12.0,
    )

    # 3. Bhadla Solar Park, Rajasthan (2.4 km x 2.4 km utility PV thermal, DGCA DigitalSky YELLOW)
    bhadla_home = GeoPoint(lat=27.5390, lon=71.9150)
    bhadla_airspace = AirspaceConfig(
        site_name="Bhadla Solar Park, Rajasthan",
        home=bhadla_home,
        boundary=_box_polygon("Bhadla 2.4km Solar Park Perimeter", bhadla_home, 1200.0, 1200.0),
        no_fly_zones=[
            GeofencePolygon(
                name="HV Switchyard 220kV NFZ",
                vertices=_rect_vertices(bhadla_home, -520.0, -340.0, 420.0, 620.0),
            )
        ],
        max_alt_m=120.0,
        high_risk_alt_m=80.0,
        min_battery_pct=30.0,
        high_risk_battery_pct=45.0,
        max_wind_mps=12.0,
    )

    # 4. Mojave Solar Array, CA (FAA Part 108 / Class G LAANC)
    mojave_home = GeoPoint(lat=35.0110, lon=-117.8840)
    mojave_airspace = AirspaceConfig(
        site_name="Mojave Solar Array, CA",
        home=mojave_home,
        boundary=_box_polygon("Mojave Solar Perimeter", mojave_home, 500.0, 500.0),
        no_fly_zones=[
            GeofencePolygon(
                name="High-Voltage Substation NFZ",
                vertices=_rect_vertices(mojave_home, -180.0, -80.0, 90.0, 190.0),
            )
        ],
        max_alt_m=120.0,
        high_risk_alt_m=80.0,
        min_battery_pct=30.0,
        high_risk_battery_pct=45.0,
        max_wind_mps=12.0,
    )

    # 5. Singapore Jurong Port (CAAS Controlled Permit)
    singapore_home = GeoPoint(lat=1.2644, lon=103.8220)
    singapore_airspace = AirspaceConfig(
        site_name="Singapore Jurong Port",
        home=singapore_home,
        boundary=_box_polygon("Jurong Port Berth Perimeter", singapore_home, 350.0, 380.0),
        no_fly_zones=[
            GeofencePolygon(
                name="Crane Corridor NFZ",
                vertices=_rect_vertices(singapore_home, 60.0, 150.0, -170.0, -70.0),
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
            name="PX4 SITL Test Yard (Zurich)",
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
            domain="test_yard",
            regulator="EASA_OPEN",
            airspace_zone="GREEN",
            regulatory_metadata={"category": "OPEN_A3", "authority": "FOCA Switzerland"},
            max_route_m=1500.0,
            max_waypoints=6,
            docks=[
                DockStation(
                    dock_id="zrh-dock-1", name="Dock Alpha (Main Pad)", location=zurich_home
                ),
                DockStation(
                    dock_id="zrh-dock-2",
                    name="Dock Bravo (North Gate)",
                    location=offset_point(zurich_home, 140.0, 20.0),
                ),
                DockStation(
                    dock_id="zrh-dock-3",
                    name="Dock Charlie (East Apron)",
                    location=offset_point(zurich_home, 10.0, 150.0),
                ),
            ],
            ralp_pad=offset_point(zurich_home, 65.0, -85.0),
            named_assets=[
                NamedAsset(
                    asset_id="zrh-north-gate",
                    name="North Perimeter Gate",
                    asset_type="gate",
                    location=offset_point(zurich_home, 120.0, 0.0),
                ),
                NamedAsset(
                    asset_id="zrh-test-pad",
                    name="East Calibration Pad",
                    asset_type="pad",
                    location=offset_point(zurich_home, 30.0, 90.0),
                ),
            ],
        ),
        SitePreset(
            site_id="rotterdam_refinery",
            name="Rotterdam Petrochemical Terminal",
            region="Europe · Netherlands",
            industry="Oil & Gas Refining",
            description="Coastal petrochemical tank farm under EASA SORA / U-Space Specific with East Substation NFZ.",
            airspace=rotterdam_airspace,
            sample_instructions=[
                "Inspect the north tank manifold 60m north-west at 40m altitude and return home.",
                "Inspect the east berth perimeter 90m east at 85m altitude and return home.",
            ],
            is_active=False,
            domain="refinery_og",
            regulator="EASA_SORA",
            airspace_zone="U_SPACE_SPECIFIC",
            regulatory_metadata={"sora_sail": "SAIL_II", "authority": "ILT Netherlands / EASA"},
            max_route_m=2400.0,
            max_waypoints=24,
            docks=[
                DockStation(
                    dock_id="rtm-dock-1",
                    name="Dock North (Tank Farm Control)",
                    location=rotterdam_home,
                ),
                DockStation(
                    dock_id="rtm-dock-2",
                    name="Dock West (Jetty 4 Manifold)",
                    location=offset_point(rotterdam_home, -120.0, -240.0),
                ),
                DockStation(
                    dock_id="rtm-dock-3",
                    name="Dock South (Pipeline Valve Yard)",
                    location=offset_point(rotterdam_home, -260.0, 90.0),
                ),
            ],
            ralp_pad=offset_point(rotterdam_home, -90.0, -110.0),
            named_assets=[
                NamedAsset(
                    asset_id="rtm-tank-manifold",
                    name="North Tank Farm Manifold",
                    asset_type="tank_farm",
                    location=offset_point(rotterdam_home, 140.0, -120.0),
                    polygon=_rect_vertices(rotterdam_home, 80.0, 210.0, -210.0, -40.0),
                ),
                NamedAsset(
                    asset_id="rtm-jetty-pipe",
                    name="West Berth Pipeline Rack",
                    asset_type="pipeline",
                    location=offset_point(rotterdam_home, -60.0, -220.0),
                ),
                NamedAsset(
                    asset_id="rtm-flare-deck",
                    name="South Flare Monitoring Deck",
                    asset_type="flare",
                    location=offset_point(rotterdam_home, -210.0, 40.0),
                ),
            ],
        ),
        SitePreset(
            site_id="bhadla_solar_rajasthan",
            name="Bhadla Solar Park, Rajasthan",
            region="APAC · India (Thar Desert)",
            industry="Utility Solar PV Thermography",
            description=(
                "2.4 km x 2.4 km utility-scale solar PV complex in Rajasthan under DGCA DigitalSky "
                "YELLOW airspace with HV Switchyard 220kV NFZ and 3 inverter-block DiaB docks."
            ),
            airspace=bhadla_airspace,
            sample_instructions=[
                "Run an IEC TS 62446-3 thermal lawnmower grid over Block B-04 PV Array at 25m AGL.",
                "Inspect Inverter Station 2 and patrol the North Perimeter Fence at 30m AGL.",
            ],
            is_active=False,
            domain="solar_pv_thermal",
            regulator="DGCA_INDIA",
            airspace_zone="YELLOW",
            regulatory_metadata={
                "digitalsky_zone": "YELLOW",
                "permission_artefact_required": True,
                "npnt_compliant": True,
                "authority": "DGCA India / AAI DigitalSky",
            },
            max_route_m=6000.0,
            max_waypoints=120,
            docks=[
                DockStation(
                    dock_id="bhd-dock-1",
                    name="Dock B-01 (Central Inverter Hub)",
                    location=offset_point(bhadla_home, -55.0, 20.0),
                ),
                DockStation(
                    dock_id="bhd-dock-2",
                    name="Dock B-04 (Block B-04 North Relay)",
                    location=offset_point(bhadla_home, 620.0, -380.0),
                ),
                DockStation(
                    dock_id="bhd-dock-3",
                    name="Dock B-09 (South-West Array Relay)",
                    location=offset_point(bhadla_home, -540.0, -610.0),
                ),
            ],
            ralp_pad=offset_point(bhadla_home, 180.0, 260.0),
            named_assets=[
                NamedAsset(
                    asset_id="bhd-block-b04",
                    name="Block B-04 PV Array",
                    asset_type="solar_pv_block",
                    location=offset_point(bhadla_home, 180.0, -140.0),
                    polygon=_rect_vertices(bhadla_home, 60.0, 300.0, -280.0, -20.0),
                ),
                NamedAsset(
                    asset_id="bhd-inverter-2",
                    name="Inverter Station 2",
                    asset_type="inverter_station",
                    location=offset_point(bhadla_home, 120.0, -450.0),
                ),
                NamedAsset(
                    asset_id="bhd-north-fence",
                    name="North Perimeter Fence",
                    asset_type="perimeter_fence",
                    location=offset_point(bhadla_home, 980.0, 0.0),
                    polygon=[
                        offset_point(bhadla_home, 980.0, -700.0),
                        offset_point(bhadla_home, 980.0, 700.0),
                    ],
                ),
            ],
        ),
        SitePreset(
            site_id="mojave_solar",
            name="Mojave Solar Array, CA",
            region="North America · California",
            industry="Utility Solar PV",
            description="Desert solar inverter blocks under FAA Part 108 / Class G LAANC with HV Substation NFZ.",
            airspace=mojave_airspace,
            sample_instructions=[
                "Fly thermal row inspection 80m north at 35m altitude and return home.",
                "Perform high-elevation overview 100m west at 90m altitude and return home.",
            ],
            is_active=False,
            domain="solar_pv_thermal",
            regulator="FAA_PART_108",
            airspace_zone="CLASS_G_LAANC",
            regulatory_metadata={"laanc_ceiling_ft": 400, "authority": "FAA"},
            max_route_m=3000.0,
            max_waypoints=60,
            docks=[
                DockStation(
                    dock_id="mjv-dock-1", name="Dock West (O&M Yard)", location=mojave_home
                ),
                DockStation(
                    dock_id="mjv-dock-2",
                    name="Dock North (Array Sector A)",
                    location=offset_point(mojave_home, 280.0, -120.0),
                ),
                DockStation(
                    dock_id="mjv-dock-3",
                    name="Dock South (Array Sector C)",
                    location=offset_point(mojave_home, -260.0, -180.0),
                ),
            ],
            ralp_pad=offset_point(mojave_home, 110.0, 140.0),
            named_assets=[
                NamedAsset(
                    asset_id="mjv-sector-a",
                    name="Sector A PV Strings",
                    asset_type="solar_pv_block",
                    location=offset_point(mojave_home, 190.0, -140.0),
                    polygon=_rect_vertices(mojave_home, 110.0, 270.0, -240.0, -40.0),
                ),
                NamedAsset(
                    asset_id="mjv-inv-west",
                    name="West Inverter Skid",
                    asset_type="inverter_station",
                    location=offset_point(mojave_home, -50.0, -200.0),
                ),
            ],
        ),
        SitePreset(
            site_id="singapore_port",
            name="Singapore Jurong Port",
            region="APAC · Singapore",
            industry="Maritime Logistics",
            description="Automated container & bulk terminal patrol range under CAAS Controlled Permit with Crane Corridor NFZ.",
            airspace=singapore_airspace,
            sample_instructions=[
                "Inspect berth quay wall 70m east at 30m altitude and return home.",
                "Conduct high-altitude yard sweep 90m south at 85m altitude and return home.",
            ],
            is_active=False,
            domain="port_security",
            regulator="CAAS_SG",
            airspace_zone="CONTROLLED_PERMIT",
            regulatory_metadata={
                "permit_type": "CAAS_ACTIVITY_PERMIT",
                "authority": "CAAS Singapore",
            },
            max_route_m=2200.0,
            max_waypoints=24,
            docks=[
                DockStation(
                    dock_id="sgp-dock-1", name="Dock Quay 1 (Security HQ)", location=singapore_home
                ),
                DockStation(
                    dock_id="sgp-dock-2",
                    name="Dock East (Berth J-14)",
                    location=offset_point(singapore_home, -40.0, 220.0),
                ),
                DockStation(
                    dock_id="sgp-dock-3",
                    name="Dock South (Bulk Terminal)",
                    location=offset_point(singapore_home, -210.0, -80.0),
                ),
            ],
            ralp_pad=offset_point(singapore_home, -95.0, 120.0),
            named_assets=[
                NamedAsset(
                    asset_id="sgp-quay-wall",
                    name="East Quay Wall Berth J-14",
                    asset_type="berth",
                    location=offset_point(singapore_home, -20.0, 180.0),
                ),
                NamedAsset(
                    asset_id="sgp-yard-south",
                    name="South Container Yard",
                    asset_type="container_yard",
                    location=offset_point(singapore_home, -160.0, 40.0),
                ),
            ],
        ),
    ]


def get_site_preset(site_id: str) -> SitePreset | None:
    """Return a built-in SitePreset by `site_id`, or None if unknown."""
    for site in build_default_sites():
        if site.site_id == site_id:
            return site
    return None
