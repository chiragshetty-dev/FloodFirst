"""Drone state, kinematics, battery accounting, and safe-return feasibility."""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import List, Optional, Tuple

from config import DEFAULT_CONFIG, SimConfig


class DroneStatus(str, Enum):
    """Operational states of the single search drone."""

    IDLE_AT_BASE = "IDLE_AT_BASE"
    FLYING = "FLYING"
    SCANNING = "SCANNING"
    RETURNING = "RETURNING"
    SWAPPING_BATTERY = "SWAPPING_BATTERY"
    MISSION_COMPLETE = "MISSION_COMPLETE"


@dataclass(frozen=True)
class FlightRecord:
    """Immutable record of a flight, hover, scan, or return segment."""

    action: str
    from_pos: Tuple[float, float]
    to_pos: Tuple[float, float]
    start_time_s: float
    end_time_s: float
    duration_s: float
    energy_used_s: float
    target_id: Optional[int] = None


@dataclass(frozen=True)
class BatterySwapRecord:
    """Immutable record of a battery replacement event at base."""

    start_time_s: float
    end_time_s: float
    duration_s: float
    battery_before_s: float
    battery_after_s: float


@dataclass(frozen=True)
class FeasibilityResult:
    """Breakdown of independent battery and mission-time feasibility checks."""

    battery_feasible: bool
    mission_time_feasible: bool
    outbound_time_s: float
    scan_time_s: float
    return_time_s: float
    total_energy_needed_s: float

    @property
    def is_feasible(self) -> bool:
        """True only when both battery and mission-time constraints pass."""
        return self.battery_feasible and self.mission_time_feasible


@dataclass
class DroneState:
    """Mutable physical state and history of the single search drone."""

    x: float
    y: float
    battery_remaining_s: float
    battery_capacity_s: float
    battery_reserve_s: float
    current_time_s: float = 0.0
    status: DroneStatus = DroneStatus.IDLE_AT_BASE
    current_target: Optional[int] = None
    flight_history: List[FlightRecord] = field(default_factory=list)
    battery_swap_history: List[BatterySwapRecord] = field(default_factory=list)


def euclidean_distance(pos_a: Tuple[float, float], pos_b: Tuple[float, float]) -> float:
    """Compute straight-line Euclidean distance in metres between two 2D points."""
    return math.hypot(pos_b[0] - pos_a[0], pos_b[1] - pos_a[1])


def compute_travel_time(
    pos_a: Tuple[float, float],
    pos_b: Tuple[float, float],
    speed_m_per_s: float,
) -> float:
    """Compute straight-line travel time in seconds at `speed_m_per_s`."""
    if speed_m_per_s <= 0.0:
        raise ValueError("speed_m_per_s must be positive.")
    return euclidean_distance(pos_a, pos_b) / speed_m_per_s


class Drone:
    """Models drone flight, hovering/scanning consumption, and battery swaps."""

    def __init__(self, config: SimConfig = DEFAULT_CONFIG) -> None:
        self._validate_config(config)
        self.config = config
        base_x, base_y = config.base_position
        reserve_s = config.battery_capacity_s * config.battery_reserve_fraction
        self.state = DroneState(
            x=float(base_x),
            y=float(base_y),
            battery_remaining_s=float(config.battery_capacity_s),
            battery_capacity_s=float(config.battery_capacity_s),
            battery_reserve_s=float(reserve_s),
        )

    @staticmethod
    def _validate_config(config: SimConfig) -> None:
        if config.drone_speed_m_per_s <= 0.0:
            raise ValueError("drone_speed_m_per_s must be positive.")
        if config.scan_duration_s < 0.0:
            raise ValueError("scan_duration_s cannot be negative.")
        if config.battery_capacity_s <= 0.0:
            raise ValueError("battery_capacity_s must be positive.")
        if not (0.0 <= config.battery_reserve_fraction < 1.0):
            raise ValueError("battery_reserve_fraction must be in [0.0, 1.0).")
        if config.battery_swap_duration_s < 0.0:
            raise ValueError("battery_swap_duration_s cannot be negative.")
        if config.mission_duration_s <= 0.0:
            raise ValueError("mission_duration_s must be positive.")

    @property
    def position(self) -> Tuple[float, float]:
        """Current (x, y) coordinates of the drone."""
        return (self.state.x, self.state.y)

    @property
    def reserve_battery_s(self) -> float:
        """Protected battery reserve in flight-equivalent seconds."""
        return self.state.battery_reserve_s

    @property
    def max_usable_battery_s(self) -> float:
        """Total usable battery per full charge excluding the protected reserve."""
        return self.state.battery_capacity_s * (1.0 - self.config.battery_reserve_fraction)

    @property
    def available_usable_battery_s(self) -> float:
        """Remaining usable battery above the protected reserve."""
        return max(0.0, self.state.battery_remaining_s - self.state.battery_reserve_s)

    @property
    def is_at_base(self) -> bool:
        """Return True if the drone is currently at the base coordinates."""
        bx, by = self.config.base_position
        return math.isclose(self.state.x, bx, abs_tol=1e-9) and math.isclose(
            self.state.y, by, abs_tol=1e-9
        )

    def travel_time(self, from_pos: Tuple[float, float], to_pos: Tuple[float, float]) -> float:
        """Compute straight-line flight time between two coordinates."""
        return compute_travel_time(from_pos, to_pos, self.config.drone_speed_m_per_s)

    def check_feasibility(self, target_pos: Tuple[float, float]) -> FeasibilityResult:
        """Evaluate battery and mission-time round-trip feasibility independently."""
        outbound = self.travel_time(self.position, target_pos)
        scan = self.config.scan_duration_s
        ret = self.travel_time(target_pos, self.config.base_position)
        total_needed = outbound + scan + ret

        battery_ok = total_needed <= self.available_usable_battery_s + 1e-9
        mission_time_ok = (self.state.current_time_s + total_needed) <= self.config.mission_duration_s + 1e-9

        return FeasibilityResult(
            battery_feasible=battery_ok,
            mission_time_feasible=mission_time_ok,
            outbound_time_s=outbound,
            scan_time_s=scan,
            return_time_s=ret,
            total_energy_needed_s=total_needed,
        )

    def is_battery_feasible(self, target_pos: Tuple[float, float]) -> bool:
        """Return True if round-trip energy fits within remaining usable battery."""
        return self.check_feasibility(target_pos).battery_feasible

    def is_mission_time_feasible(self, target_pos: Tuple[float, float]) -> bool:
        """Return True if round-trip duration fits within remaining mission time."""
        return self.check_feasibility(target_pos).mission_time_feasible

    def is_physically_feasible(self, target_pos: Tuple[float, float]) -> bool:
        """Return True if both battery and mission-time constraints are satisfied."""
        return self.check_feasibility(target_pos).is_feasible

    def _consume_energy_and_time(self, duration_s: float, allow_reserve: bool = False) -> None:
        """Deduct flight-equivalent seconds from battery and advance mission clock."""
        if duration_s < 0.0:
            raise ValueError("duration_s cannot be negative.")
        min_allowed = 0.0 if allow_reserve else self.state.battery_reserve_s
        if self.state.battery_remaining_s - duration_s < min_allowed - 1e-9:
            raise ValueError(
                f"Operation requires {duration_s:.2f}s, which violates minimum battery "
                f"threshold {min_allowed:.2f}s (remaining: {self.state.battery_remaining_s:.2f}s)."
            )
        self.state.battery_remaining_s = max(0.0, self.state.battery_remaining_s - duration_s)
        self.state.current_time_s += duration_s

    def fly_to(
        self,
        target_pos: Tuple[float, float],
        target_id: Optional[int] = None,
        allow_reserve: bool = False,
    ) -> float:
        """Fly straight-line to `target_pos`, updating position, time, battery, and history."""
        start_pos = self.position
        duration = self.travel_time(start_pos, target_pos)
        start_t = self.state.current_time_s

        self.state.status = DroneStatus.FLYING
        self.state.current_target = target_id
        self._consume_energy_and_time(duration, allow_reserve=allow_reserve)
        self.state.x, self.state.y = float(target_pos[0]), float(target_pos[1])

        self.state.flight_history.append(
            FlightRecord(
                action="FLY",
                from_pos=start_pos,
                to_pos=(self.state.x, self.state.y),
                start_time_s=start_t,
                end_time_s=self.state.current_time_s,
                duration_s=duration,
                energy_used_s=duration,
                target_id=target_id,
            )
        )
        return duration

    def hover(self, duration_s: float, action: str = "HOVER", target_id: Optional[int] = None) -> float:
        """Hover for `duration_s`, consuming battery at the same rate as flying."""
        pos = self.position
        start_t = self.state.current_time_s
        self._consume_energy_and_time(duration_s, allow_reserve=False)

        self.state.flight_history.append(
            FlightRecord(
                action=action,
                from_pos=pos,
                to_pos=pos,
                start_time_s=start_t,
                end_time_s=self.state.current_time_s,
                duration_s=duration_s,
                energy_used_s=duration_s,
                target_id=target_id,
            )
        )
        return duration_s

    def scan_building(self, target_id: int) -> float:
        """Hover and scan `target_id` for `scan_duration_s`."""
        self.state.status = DroneStatus.SCANNING
        self.state.current_target = target_id
        return self.hover(self.config.scan_duration_s, action="SCAN", target_id=target_id)

    def return_to_base(self) -> float:
        """Fly back to base, preserving at least the protected battery reserve."""
        start_pos = self.position
        base_pos = self.config.base_position
        duration = self.travel_time(start_pos, base_pos)
        start_t = self.state.current_time_s

        self.state.status = DroneStatus.RETURNING
        self.state.current_target = None
        self._consume_energy_and_time(duration, allow_reserve=False)
        self.state.x, self.state.y = float(base_pos[0]), float(base_pos[1])
        self.state.status = DroneStatus.IDLE_AT_BASE

        self.state.flight_history.append(
            FlightRecord(
                action="RETURN",
                from_pos=start_pos,
                to_pos=base_pos,
                start_time_s=start_t,
                end_time_s=self.state.current_time_s,
                duration_s=duration,
                energy_used_s=duration,
                target_id=None,
            )
        )
        return duration

    def can_replace_battery(self) -> bool:
        """Return True if the drone is at base and mission time remains after swap."""
        if not self.is_at_base:
            return False
        return (
            self.state.current_time_s + self.config.battery_swap_duration_s
            < self.config.mission_duration_s
        )

    def replace_battery(self) -> bool:
        """Replace the battery at base if enough mission time remains to relaunch."""
        if not self.is_at_base:
            raise ValueError("Cannot replace battery while away from base.")
        if not self.can_replace_battery():
            self.state.status = DroneStatus.MISSION_COMPLETE
            return False

        self.state.status = DroneStatus.SWAPPING_BATTERY
        start_t = self.state.current_time_s
        swap_s = self.config.battery_swap_duration_s
        battery_before = self.state.battery_remaining_s

        self.state.current_time_s += swap_s
        self.state.battery_remaining_s = self.state.battery_capacity_s
        self.state.status = DroneStatus.IDLE_AT_BASE

        self.state.battery_swap_history.append(
            BatterySwapRecord(
                start_time_s=start_t,
                end_time_s=self.state.current_time_s,
                duration_s=swap_s,
                battery_before_s=battery_before,
                battery_after_s=self.state.battery_remaining_s,
            )
        )
        return True
