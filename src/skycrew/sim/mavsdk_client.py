"""Real MAVSDK 4.3.0 flight client for headless PX4 SITL.

No silent fallbacks: if MAVSDK cannot connect to PX4 SITL, telemetry is missing,
or PX4 fails to become armable within timeout, MavsdkFlightError is raised.
"""

from __future__ import annotations

import contextlib
import math
import time
from typing import Protocol

from mavsdk import ComponentType, Configuration, ConnectionResult, Mavsdk
from mavsdk.plugins.action import Action, ActionError
from mavsdk.plugins.mission import Mission, MissionError, MissionItem
from mavsdk.plugins.mission import MissionPlan as MavMissionPlan
from mavsdk.plugins.telemetry import FixType, FlightMode, LandedState, Telemetry

from skycrew.models import GeoPoint, TelemetryState, Waypoint


class MavsdkFlightError(RuntimeError):
    """Raised when PX4 SITL connection, telemetry, or flight command fails."""


class FlightClient(Protocol):
    """Minimal flight-control interface shared by MavsdkClient and test doubles."""

    address: str

    def connect(self, timeout_s: float = 30.0) -> None: ...

    def read_telemetry(self) -> TelemetryState: ...

    def get_home(self) -> GeoPoint: ...

    def arm(self) -> None: ...

    def takeoff(self, alt_m: float, timeout_s: float = 45.0) -> None: ...

    def upload_and_start_mission(
        self, waypoints: list[Waypoint], *, capture_photos: bool = False
    ) -> None: ...

    def mission_progress(self) -> tuple[int, int]: ...

    def is_mission_finished(self) -> bool: ...

    def hold(self) -> None: ...

    def start_mission(self) -> None: ...

    def goto_location(self, lat: float, lon: float, alt_m: float) -> None: ...

    def land(self) -> None: ...

    def return_to_launch(self) -> None: ...

    def landed_state(self) -> str: ...

    def flight_mode(self) -> str: ...

    def close(self) -> None: ...


class MavsdkClient:
    """Synchronous MAVSDK 4.3.0 wrapper communicating directly with PX4 SITL."""

    def __init__(self, address: str, *, wind_mps: float | None = None) -> None:
        if not address or not address.strip():
            raise MavsdkFlightError("MAVSDK address cannot be empty.")
        self.address = address.strip()
        self._wind_mps_override: float | None = wind_mps
        self._cfg: Configuration | None = None
        self._sdk: Mavsdk | None = None
        self._system = None
        self._action: Action | None = None
        self._telemetry: Telemetry | None = None
        self._mission: Mission | None = None

    def set_wind_override(self, wind_mps: float | None) -> None:
        """Set or clear an external anemometer/METAR wind speed override (m/s)."""
        if wind_mps is not None and wind_mps < 0.0:
            raise ValueError("wind_mps override cannot be negative.")
        self._wind_mps_override = wind_mps

    def _require_connected(self) -> tuple[Action, Telemetry, Mission]:
        if (
            self._action is None
            or self._telemetry is None
            or self._mission is None
            or self._system is None
        ):
            raise MavsdkFlightError("MavsdkClient is not connected. Call connect() first.")
        return self._action, self._telemetry, self._mission

    def connect(self, timeout_s: float = 30.0, ready_timeout_s: float = 45.0) -> None:
        """Connect to PX4 SITL and wait until position, home, and armable health are ready."""
        cfg = Configuration.create_with_component_type(ComponentType.GROUND_STATION)
        sdk = Mavsdk(cfg)
        result = sdk.add_any_connection(self.address)
        if result != ConnectionResult.SUCCESS:
            sdk.destroy()
            raise MavsdkFlightError(
                f"MAVSDK failed to open connection '{self.address}': {result.name}"
            )

        system = sdk.first_autopilot(timeout_s=timeout_s)
        if system is None:
            sdk.destroy()
            raise MavsdkFlightError(
                f"Timed out after {timeout_s:.1f}s waiting for PX4 autopilot at '{self.address}'."
            )

        self._cfg = cfg
        self._sdk = sdk
        self._system = system
        self._action = Action(system)
        self._telemetry = Telemetry(system)
        self._mission = Mission(system)

        deadline = time.monotonic() + ready_timeout_s
        last_health = None
        while time.monotonic() < deadline:
            health = self._telemetry.health()
            pos = self._telemetry.position()
            bat = self._telemetry.battery()
            last_health = health
            pos_ready = not (math.isnan(pos.latitude_deg) or math.isnan(pos.longitude_deg))
            bat_ready = not math.isnan(bat.remaining_percent)
            if (
                health.is_global_position_ok
                and health.is_home_position_ok
                and health.is_armable
                and pos_ready
                and bat_ready
            ):
                return
            time.sleep(0.5)

        raise MavsdkFlightError(
            f"PX4 connected at '{self.address}' but did not become armable within "
            f"{ready_timeout_s:.1f}s. Last health={last_health}"
        )

    def read_telemetry(self, *, wind_mps: float | None = None) -> TelemetryState:
        _, telemetry, _ = self._require_connected()
        pos = telemetry.position()
        bat = telemetry.battery()
        gps = telemetry.gps_info()
        armed = bool(telemetry.armed())
        connected = bool(self._system.is_connected())

        if math.isnan(pos.latitude_deg) or math.isnan(pos.longitude_deg):
            raise MavsdkFlightError("PX4 telemetry returned NaN latitude/longitude.")
        if math.isnan(bat.remaining_percent):
            raise MavsdkFlightError("PX4 telemetry returned NaN battery remaining_percent.")

        rel_alt = 0.0 if math.isnan(pos.relative_altitude_m) else float(pos.relative_altitude_m)
        bat_pct = float(bat.remaining_percent)
        if 0.0 <= bat_pct <= 1.0 and bat.voltage_v > 1.0:
            # Handle 0..1 normalized battery streams if firmware reports fraction
            bat_pct = bat_pct * 100.0
        bat_pct = max(0.0, min(100.0, bat_pct))

        gps_fix = gps.fix_type in (
            FixType.FIX_3D,
            FixType.FIX_DGPS,
            FixType.RTK_FLOAT,
            FixType.RTK_FIXED,
        )
        effective_wind = (
            wind_mps
            if wind_mps is not None
            else (self._wind_mps_override if self._wind_mps_override is not None else 0.0)
        )
        return TelemetryState(
            position=GeoPoint(lat=float(pos.latitude_deg), lon=float(pos.longitude_deg)),
            alt_m=round(rel_alt, 3),
            battery_pct=round(bat_pct, 2),
            wind_mps=max(0.0, round(float(effective_wind), 2)),
            gps_fix=gps_fix,
            link_ok=connected,
            armed=armed,
        )

    def get_home(self) -> GeoPoint:
        _, telemetry, _ = self._require_connected()
        home = telemetry.home()
        if math.isnan(home.latitude_deg) or math.isnan(home.longitude_deg):
            pos = telemetry.position()
            if math.isnan(pos.latitude_deg) or math.isnan(pos.longitude_deg):
                raise MavsdkFlightError("PX4 home position is unavailable (NaN).")
            return GeoPoint(lat=float(pos.latitude_deg), lon=float(pos.longitude_deg))
        return GeoPoint(lat=float(home.latitude_deg), lon=float(home.longitude_deg))

    def arm(self) -> None:
        action, _, _ = self._require_connected()
        try:
            action.arm()
        except ActionError as exc:
            raise MavsdkFlightError(f"PX4 arm() failed: {exc}") from exc

    def takeoff(self, alt_m: float, timeout_s: float = 45.0) -> None:
        action, telemetry, _ = self._require_connected()
        try:
            action.set_takeoff_altitude(float(alt_m))
            action.takeoff()
        except ActionError as exc:
            raise MavsdkFlightError(f"PX4 takeoff({alt_m}m) failed: {exc}") from exc

        deadline = time.monotonic() + timeout_s
        target = float(alt_m) * 0.85
        while time.monotonic() < deadline:
            pos = telemetry.position()
            mode = telemetry.flight_mode()
            if (
                not math.isnan(pos.relative_altitude_m)
                and pos.relative_altitude_m >= target
                and mode == FlightMode.HOLD
            ):
                return
            time.sleep(0.4)
        raise MavsdkFlightError(
            f"PX4 takeoff did not reach {target:.1f}m / HOLD within {timeout_s:.1f}s."
        )

    def upload_mission(
        self,
        waypoints: list[Waypoint],
        *,
        capture_photos: bool = False,
    ) -> None:
        """Clear and upload a waypoint mission to PX4, optionally triggering photos per waypoint."""
        _, _, mission = self._require_connected()
        if not waypoints:
            raise MavsdkFlightError("Cannot upload empty waypoint list to PX4.")
        cam_action = (
            MissionItem.CameraAction.TAKE_PHOTO if capture_photos else MissionItem.CameraAction.NONE
        )
        try:
            mission.clear_mission()
            items = [
                MissionItem(
                    latitude_deg=wp.lat,
                    longitude_deg=wp.lon,
                    relative_altitude_m=wp.alt_m,
                    speed_m_s=wp.speed_mps,
                    is_fly_through=False,
                    acceptance_radius_m=3.0,
                    camera_action=cam_action,
                    vehicle_action=MissionItem.VehicleAction.NONE,
                )
                for wp in waypoints
            ]
            mission.set_return_to_launch_after_mission(False)
            mission.upload_mission(MavMissionPlan(items))
        except MissionError as exc:
            raise MavsdkFlightError(f"PX4 mission upload failed: {exc}") from exc

    def upload_and_start_mission(
        self,
        waypoints: list[Waypoint],
        *,
        capture_photos: bool = False,
    ) -> None:
        _, _, mission = self._require_connected()
        self.upload_mission(waypoints, capture_photos=capture_photos)
        try:
            # Allow PX4 navigator to finish asynchronous mission feasibility check before switching to Mission mode
            time.sleep(1.0)
            try:
                mission.start_mission()
            except MissionError:
                time.sleep(1.0)
                mission.start_mission()
        except MissionError as exc:
            raise MavsdkFlightError(f"PX4 mission start failed: {exc}") from exc

    def goto_location(
        self,
        lat: float,
        lon: float,
        alt_m: float,
        yaw_deg: float = float("nan"),
    ) -> None:
        """Command the autopilot to fly to a target WGS-84 location at relative `alt_m` AGL."""
        action, telemetry, _ = self._require_connected()
        home = telemetry.home()
        base_alt_m = 0.0
        if not math.isnan(home.absolute_altitude_m):
            base_alt_m = float(home.absolute_altitude_m)
        else:
            pos = telemetry.position()
            if not math.isnan(pos.absolute_altitude_m) and not math.isnan(pos.relative_altitude_m):
                base_alt_m = float(pos.absolute_altitude_m - pos.relative_altitude_m)
        abs_alt = base_alt_m + float(alt_m)
        try:
            action.goto_location(float(lat), float(lon), abs_alt, float(yaw_deg))
        except ActionError as exc:
            raise MavsdkFlightError(
                f"PX4 goto_location({lat:.6f}, {lon:.6f}, {alt_m:.1f}m) failed: {exc}"
            ) from exc

    def mission_progress(self) -> tuple[int, int]:
        _, _, mission = self._require_connected()
        prog = mission.mission_progress()
        return int(prog.current), int(prog.total)

    def is_mission_finished(self) -> bool:
        _, _, mission = self._require_connected()
        return bool(mission.is_mission_finished())

    def return_to_launch(self) -> None:
        action, _, _ = self._require_connected()
        try:
            action.return_to_launch()
        except ActionError as exc:
            raise MavsdkFlightError(f"PX4 return_to_launch() failed: {exc}") from exc

    def land(self) -> None:
        action, _, _ = self._require_connected()
        try:
            action.land()
        except ActionError as exc:
            raise MavsdkFlightError(f"PX4 land() failed: {exc}") from exc

    def hold(self) -> None:
        action, _, _ = self._require_connected()
        try:
            action.hold()
        except ActionError as exc:
            raise MavsdkFlightError(f"PX4 hold() failed: {exc}") from exc

    def start_mission(self) -> None:
        _, _, mission = self._require_connected()
        try:
            mission.start_mission()
        except MissionError as exc:
            raise MavsdkFlightError(f"PX4 start_mission() failed: {exc}") from exc

    def landed_state(self) -> str:
        _, telemetry, _ = self._require_connected()
        state = telemetry.landed_state()
        if state == LandedState.ON_GROUND:
            return "ON_GROUND"
        if state == LandedState.IN_AIR:
            return "IN_AIR"
        if state == LandedState.TAKING_OFF:
            return "TAKING_OFF"
        if state == LandedState.LANDING:
            return "LANDING"
        return "UNKNOWN"

    def flight_mode(self) -> str:
        _, telemetry, _ = self._require_connected()
        return telemetry.flight_mode().name

    def close(self) -> None:
        for plugin in (self._mission, self._telemetry, self._action):
            if plugin is not None:
                with contextlib.suppress(Exception):
                    plugin.destroy()
        self._mission = None
        self._telemetry = None
        self._action = None
        if self._sdk is not None:
            with contextlib.suppress(Exception):
                self._sdk.destroy()
            self._sdk = None
        if self._cfg is not None:
            with contextlib.suppress(Exception):
                self._cfg.destroy()
            self._cfg = None
        self._system = None
