"""Search planners and rescue-alert classification (strictly truth-blind).

Implements five planners sharing identical physical battery, safe-return,
mission-duration, and one-inspection-per-building constraints:
1. ZigzagPlanner
2. ProbabilityFirstPlanner
3. MostUrgentFirstPlanner
4. FloodFirstNoUrgencyPlanner
5. FloodFirstPlanner (full deadline-aware scoring)

Note on constant detection probability `d`:
When `d` is identical across all buildings, `d` scales every building's
expected detection value proportionally without changing relative rankings
within a single decision step. It is retained in the score formula because
visibility/detection probability can vary per building in future extensions.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple

from config import DEFAULT_CONFIG, SimConfig
from drone import compute_travel_time
from world import BuildingBelief


class AlertState(str, Enum):
    """Per-building status tracked without duplicate alerts."""

    EXPIRED = "EXPIRED"
    DEADLINE_INFEASIBLE = "DEADLINE_INFEASIBLE"
    TEMPORARILY_PHYSICALLY_INFEASIBLE = "TEMPORARILY_PHYSICALLY_INFEASIBLE"
    FOUND = "FOUND"


@dataclass(frozen=True)
class PlannerContext:
    """Truth-free snapshot provided to planners at each decision point."""

    buildings: List[BuildingBelief]
    drone_pos: Tuple[float, float]
    base_pos: Tuple[float, float]
    battery_remaining_s: float
    battery_reserve_s: float
    current_time_s: float
    config: SimConfig = field(default=DEFAULT_CONFIG)


@dataclass(frozen=True)
class ScoredCandidate:
    """Diagnostic breakdown for scored planners."""

    building_id: int
    travel_time_s: float
    scan_time_s: float
    slack_s: float
    urgency: float
    score: float


class BasePlanner:
    """Abstract base class for all FloodFirst and baseline planners."""

    name: str = "base"

    def __init__(self, config: SimConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.alerts: Dict[int, AlertState] = {}

    def _travel_time(
        self,
        from_pos: Tuple[float, float],
        to_pos: Tuple[float, float],
        context: PlannerContext,
    ) -> float:
        return compute_travel_time(from_pos, to_pos, context.config.drone_speed_m_per_s)

    def _is_physically_feasible(
        self, building: BuildingBelief, context: PlannerContext
    ) -> Tuple[bool, float]:
        """Check battery+reserve and mission-duration round-trip feasibility.

        Returns `(is_feasible, outbound_travel_time_s)`.
        """
        b_pos = (building.x, building.y)
        t_to = self._travel_time(context.drone_pos, b_pos, context)
        t_scan = context.config.scan_duration_s
        t_back = self._travel_time(b_pos, context.base_pos, context)
        roundtrip = t_to + t_scan + t_back

        usable_battery = context.battery_remaining_s - context.battery_reserve_s
        battery_ok = roundtrip <= usable_battery + 1e-9
        mission_ok = (context.current_time_s + roundtrip) <= context.config.mission_duration_s + 1e-9
        return (battery_ok and mission_ok), t_to

    def _update_alerts(self, context: PlannerContext) -> None:
        """Update per-building alert states without creating duplicates."""
        t_now = context.current_time_s
        t_scan = context.config.scan_duration_s

        for b in context.buildings:
            bid = b.building_id
            if b.found:
                self.alerts[bid] = AlertState.FOUND
                continue
            if b.inspected:
                self.alerts.pop(bid, None)
                continue

            phys_ok, t_to = self._is_physically_feasible(b, context)
            if t_now >= b.deadline:
                self.alerts[bid] = AlertState.EXPIRED
            elif t_now + t_to + t_scan > b.deadline:
                self.alerts[bid] = AlertState.DEADLINE_INFEASIBLE
            elif not phys_ok:
                self.alerts[bid] = AlertState.TEMPORARILY_PHYSICALLY_INFEASIBLE
            else:
                self.alerts.pop(bid, None)

    def get_urgent_alerts(self) -> List[int]:
        """Return sorted IDs of buildings in EXPIRED or DEADLINE_INFEASIBLE state."""
        return sorted(
            bid
            for bid, state in self.alerts.items()
            if state in (AlertState.EXPIRED, AlertState.DEADLINE_INFEASIBLE)
        )

    def get_temporarily_infeasible(self) -> List[int]:
        """Return sorted IDs of buildings currently blocked only by battery/sortie limits."""
        return sorted(
            bid
            for bid, state in self.alerts.items()
            if state == AlertState.TEMPORARILY_PHYSICALLY_INFEASIBLE
        )

    def _feasible_uninspected(
        self, context: PlannerContext
    ) -> List[Tuple[BuildingBelief, float]]:
        """Return `(building, travel_time_s)` for all uninspected, physically feasible buildings."""
        candidates: List[Tuple[BuildingBelief, float]] = []
        for b in context.buildings:
            if b.inspected:
                continue
            phys_ok, t_to = self._is_physically_feasible(b, context)
            if phys_ok:
                candidates.append((b, t_to))
        return candidates

    def select_next(self, context: PlannerContext) -> Optional[int]:
        """Select the next `building_id` to inspect, or `None` to return to base."""
        raise NotImplementedError("Subclasses must implement select_next().")


class ZigzagPlanner(BasePlanner):
    """Fixed boustrophedon (row-by-row alternating) spatial search planner."""

    name: str = "zigzag"

    def __init__(self, config: SimConfig = DEFAULT_CONFIG) -> None:
        super().__init__(config)
        self._ordered_ids: Optional[List[int]] = None
        self._cursor: int = 0

    def _build_spatial_order(self, buildings: List[BuildingBelief]) -> List[int]:
        rows: Dict[int, List[BuildingBelief]] = {}
        for b in buildings:
            rows.setdefault(b.row, []).append(b)

        ordered: List[int] = []
        for idx, row_num in enumerate(sorted(rows)):
            reverse = (idx % 2) == 1
            row_buildings = sorted(
                rows[row_num],
                key=lambda b: (b.col, b.building_id),
                reverse=reverse,
            )
            ordered.extend(b.building_id for b in row_buildings)
        return ordered

    def select_next(self, context: PlannerContext) -> Optional[int]:
        self._update_alerts(context)
        if self._ordered_ids is None:
            self._ordered_ids = self._build_spatial_order(context.buildings)

        by_id = {b.building_id: b for b in context.buildings}
        n = len(self._ordered_ids)
        for offset in range(n):
            idx = (self._cursor + offset) % n
            bid = self._ordered_ids[idx]
            b = by_id.get(bid)
            if b is None or b.inspected:
                continue
            phys_ok, _ = self._is_physically_feasible(b, context)
            if phys_ok:
                self._cursor = (idx + 1) % n
                return bid
        return None


class ProbabilityFirstPlanner(BasePlanner):
    """Selects the physically feasible uninspected building with highest current_p."""

    name: str = "probability_first"

    def select_next(self, context: PlannerContext) -> Optional[int]:
        self._update_alerts(context)
        candidates = self._feasible_uninspected(context)
        if not candidates:
            return None
        best_b, _ = min(
            candidates,
            key=lambda item: (-item[0].current_p, item[1], item[0].building_id),
        )
        return best_b.building_id


class MostUrgentFirstPlanner(BasePlanner):
    """Selects the physically feasible building (with p >= min_p) having earliest deadline."""

    name: str = "most_urgent_first"

    def select_next(self, context: PlannerContext) -> Optional[int]:
        self._update_alerts(context)
        min_p = context.config.most_urgent_min_p
        candidates = [
            (b, t_to)
            for b, t_to in self._feasible_uninspected(context)
            if b.current_p >= min_p
        ]
        if not candidates:
            return None
        best_b, _ = min(
            candidates,
            key=lambda item: (item[0].deadline, item[1], item[0].building_id),
        )
        return best_b.building_id


class FloodFirstNoUrgencyPlanner(BasePlanner):
    """Scores physically feasible buildings by (p * d) / (travel_time + scan_time)."""

    name: str = "floodfirst_no_urgency"

    def score_candidates(self, context: PlannerContext) -> List[ScoredCandidate]:
        d = context.config.camera_detection_prob
        t_scan = context.config.scan_duration_s
        scored: List[ScoredCandidate] = []
        for b, t_to in self._feasible_uninspected(context):
            total_t = t_to + t_scan
            score = (b.current_p * d) / total_t
            scored.append(
                ScoredCandidate(
                    building_id=b.building_id,
                    travel_time_s=t_to,
                    scan_time_s=t_scan,
                    slack_s=b.deadline - (context.current_time_s + total_t),
                    urgency=1.0,
                    score=score,
                )
            )
        scored.sort(key=lambda c: (-c.score, c.building_id))
        return scored

    def select_next(self, context: PlannerContext) -> Optional[int]:
        self._update_alerts(context)
        scored = self.score_candidates(context)
        return scored[0].building_id if scored else None


class FloodFirstPlanner(BasePlanner):
    """Full deadline-aware FloodFirst planner."""

    name: str = "floodfirst"

    def score_candidates(self, context: PlannerContext) -> List[ScoredCandidate]:
        d = context.config.camera_detection_prob
        t_scan = context.config.scan_duration_s
        t_now = context.current_time_s
        u_scale = context.config.urgency_scale_s

        scored: List[ScoredCandidate] = []
        for b, t_to in self._feasible_uninspected(context):
            total_t = t_to + t_scan
            finish_t = t_now + total_t
            if finish_t > b.deadline:
                continue

            slack = b.deadline - finish_t
            if slack < 0.0:
                continue

            if math.isinf(slack):
                urgency = 0.0
            else:
                urgency = u_scale / (u_scale + slack)

            score = (b.current_p * d * urgency) / total_t
            scored.append(
                ScoredCandidate(
                    building_id=b.building_id,
                    travel_time_s=t_to,
                    scan_time_s=t_scan,
                    slack_s=slack,
                    urgency=urgency,
                    score=score,
                )
            )

        scored.sort(key=lambda c: (-c.score, c.building_id))
        return scored

    def select_next(self, context: PlannerContext) -> Optional[int]:
        self._update_alerts(context)
        scored = self.score_candidates(context)
        return scored[0].building_id if scored else None


ALL_PLANNER_NAMES: Tuple[str, ...] = (
    "zigzag",
    "probability_first",
    "most_urgent_first",
    "floodfirst_no_urgency",
    "floodfirst",
)


def create_planner(name: str, config: SimConfig = DEFAULT_CONFIG) -> BasePlanner:
    """Instantiate one of the five planners by name."""
    registry = {
        "zigzag": ZigzagPlanner,
        "probability_first": ProbabilityFirstPlanner,
        "most_urgent_first": MostUrgentFirstPlanner,
        "floodfirst_no_urgency": FloodFirstNoUrgencyPlanner,
        "floodfirst": FloodFirstPlanner,
    }
    if name not in registry:
        raise ValueError(f"Unknown planner '{name}'. Expected one of {tuple(registry)}.")
    return registry[name](config=config)
