"""Headless event-stepped mission simulator and metrics collector."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from belief import ObservationRecord, apply_observation
from camera import CameraOutcomeTable
from config import DEFAULT_CONFIG, SimConfig
from drone import Drone, euclidean_distance
from planners import BasePlanner, PlannerContext, create_planner
from world import World, generate_world


class EventType(str, Enum):
    """Structured event types emitted during a simulated mission."""

    MISSION_STARTED = "MISSION_STARTED"
    DRONE_LAUNCHED = "DRONE_LAUNCHED"
    TARGET_SELECTED = "TARGET_SELECTED"
    TRAVEL_STARTED = "TRAVEL_STARTED"
    TRAVEL_COMPLETED = "TRAVEL_COMPLETED"
    SCAN_STARTED = "SCAN_STARTED"
    SCAN_COMPLETED = "SCAN_COMPLETED"
    POSITIVE_OBSERVATION = "POSITIVE_OBSERVATION"
    NEGATIVE_OBSERVATION = "NEGATIVE_OBSERVATION"
    PROBABILITY_UPDATED = "PROBABILITY_UPDATED"
    PERSON_DETECTED = "PERSON_DETECTED"
    LATE_DETECTION = "LATE_DETECTION"
    RETURN_INITIATED = "RETURN_INITIATED"
    RETURN_COMPLETED = "RETURN_COMPLETED"
    BATTERY_REPLACED = "BATTERY_REPLACED"
    WATER_RATE_CHANGED = "WATER_RATE_CHANGED"
    MISSION_ENDED = "MISSION_ENDED"


@dataclass(frozen=True)
class MissionEvent:
    """Single timestamped mission event."""

    time_s: float
    event_type: EventType
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MissionResult:
    """Structured summary metrics recorded at the end of a simulated mission."""

    planner_name: str
    seed: int
    mission_duration_s: float = 0.0
    total_occupied: int = 0
    found_before_deadline: int = 0
    late_detections: int = 0
    people_never_found: int = 0
    buildings_visited: int = 0
    batteries_used: int = 1
    total_distance_m: float = 0.0
    total_battery_consumed_s: float = 0.0
    returned_safely: bool = True
    average_detection_time_s: Optional[float] = None
    events: List[MissionEvent] = field(default_factory=list)
    observation_records: List[ObservationRecord] = field(default_factory=list)


class Simulator:
    """Coordinates world, drone, camera, belief, and planner in event steps."""

    def __init__(
        self,
        world: World,
        planner: BasePlanner,
        seed: int,
        config: SimConfig = DEFAULT_CONFIG,
        rate_changes: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> None:
        self.world = world
        self.planner = planner
        self.seed = seed
        self.config = config
        self.drone = Drone(config=config)
        self.camera = CameraOutcomeTable(seed=seed, config=config)
        self._rate_changes: List[Tuple[float, float]] = sorted(
            rate_changes or [], key=lambda rc: rc[0]
        )
        self._rate_idx: int = 0
        self.events: List[MissionEvent] = []
        self.observation_records: List[ObservationRecord] = []

    def _log(
        self,
        event_type: EventType,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.events.append(
            MissionEvent(
                time_s=self.drone.state.current_time_s,
                event_type=event_type,
                message=message,
                details=details or {},
            )
        )

    def _apply_due_rate_changes(self) -> None:
        """Apply any scheduled water-rise rate changes at or before current_time_s."""
        while (
            self._rate_idx < len(self._rate_changes)
            and self._rate_changes[self._rate_idx][0] <= self.drone.state.current_time_s + 1e-9
        ):
            t_change, new_k = self._rate_changes[self._rate_idx]
            self.world.update_water_rise_rate(new_k, self.drone.state.current_time_s)
            self._log(
                EventType.WATER_RATE_CHANGED,
                f"Water-rise rate changed to {new_k} m/s",
                {"scheduled_time_s": t_change, "new_rate_m_per_s": new_k},
            )
            self._rate_idx += 1

    def _next_midflight_rate_change(
        self, t_depart: float, t_arrive: float
    ) -> Optional[Tuple[float, float]]:
        """Return the next rate change strictly inside (t_depart, t_arrive), if any."""
        if self._rate_idx >= len(self._rate_changes):
            return None
        t_change, new_k = self._rate_changes[self._rate_idx]
        if t_depart + 1e-9 < t_change < t_arrive - 1e-9:
            return (t_change, new_k)
        return None

    def _build_context(self) -> PlannerContext:
        """Construct a strictly truth-free PlannerContext for the active planner."""
        return PlannerContext(
            buildings=self.world.get_planner_buildings(),
            drone_pos=self.drone.position,
            base_pos=self.config.base_position,
            battery_remaining_s=self.drone.state.battery_remaining_s,
            battery_reserve_s=self.drone.reserve_battery_s,
            current_time_s=self.drone.state.current_time_s,
            config=self.config,
        )

    def run(self) -> MissionResult:
        """Execute a complete mission and return structured metrics."""
        self.events.clear()
        self.observation_records.clear()

        inspection_counts: Dict[int, int] = {}
        detection_times: List[float] = []
        found_before_deadline = 0
        late_detections = 0
        total_distance_m = 0.0
        total_battery_consumed_s = 0.0
        sortie_active = False

        self._log(
            EventType.MISSION_STARTED,
            f"Mission started with planner '{self.planner.name}' (seed={self.seed})",
            {"planner": self.planner.name, "seed": self.seed},
        )

        while self.drone.state.current_time_s < self.config.mission_duration_s - 1e-9:
            self._apply_due_rate_changes()

            context = self._build_context()
            target_id = self.planner.select_next(context)

            if target_id is None:
                if not self.drone.is_at_base:
                    start_pos = self.drone.position
                    self._log(
                        EventType.RETURN_INITIATED,
                        "Returning to base (no feasible target remaining on sortie)",
                        {"from_pos": start_pos},
                    )
                    ret_s = self.drone.return_to_base()
                    total_distance_m += euclidean_distance(start_pos, self.config.base_position)
                    total_battery_consumed_s += ret_s
                    sortie_active = False
                    self._log(
                        EventType.RETURN_COMPLETED,
                        "Returned to base",
                        {"battery_remaining_s": self.drone.state.battery_remaining_s},
                    )

                uninspected_left = any(
                    not b.inspected for b in self.world.get_planner_buildings()
                )
                already_full_at_base = (
                    self.drone.is_at_base
                    and self.drone.state.battery_remaining_s
                    >= self.drone.state.battery_capacity_s - 1e-9
                )
                if uninspected_left and not already_full_at_base and self.drone.can_replace_battery():
                    self.drone.replace_battery()
                    self._log(
                        EventType.BATTERY_REPLACED,
                        "Battery replaced at base",
                        {"battery_remaining_s": self.drone.state.battery_remaining_s},
                    )
                    continue
                break

            target_belief = self.world.get_building_belief(target_id)
            target_pos = (target_belief.x, target_belief.y)
            if not self.drone.is_physically_feasible(target_pos):
                raise RuntimeError(
                    f"Planner '{self.planner.name}' selected physically infeasible building {target_id}."
                )

            if not sortie_active and self.drone.is_at_base:
                sortie_active = True
                self._log(
                    EventType.DRONE_LAUNCHED,
                    f"Drone launched from base {self.config.base_position}",
                    {"battery_remaining_s": self.drone.state.battery_remaining_s},
                )

            self._log(
                EventType.TARGET_SELECTED,
                f"Selected building {target_id}",
                {
                    "building_id": target_id,
                    "current_p": target_belief.current_p,
                    "deadline": target_belief.deadline,
                    "alerts": {bid: st.value for bid, st in self.planner.alerts.items()},
                },
            )

            start_pos = self.drone.position
            travel_s = self.drone.travel_time(start_pos, target_pos)
            t_depart = self.drone.state.current_time_s
            t_arrive = t_depart + travel_s

            self._log(
                EventType.TRAVEL_STARTED,
                f"Traveling to building {target_id}",
                {"from_pos": start_pos, "to_pos": target_pos, "travel_time_s": travel_s},
            )

            midflight = self._next_midflight_rate_change(t_depart, t_arrive)
            if midflight is not None:
                t_change, _ = midflight
                frac = (t_change - t_depart) / travel_s
                mid_pos = (
                    start_pos[0] + frac * (target_pos[0] - start_pos[0]),
                    start_pos[1] + frac * (target_pos[1] - start_pos[1]),
                )
                step_s = self.drone.fly_to(mid_pos, target_id=target_id)
                total_distance_m += euclidean_distance(start_pos, mid_pos)
                total_battery_consumed_s += step_s
                self._apply_due_rate_changes()
                continue

            fly_s = self.drone.fly_to(target_pos, target_id=target_id)
            total_distance_m += euclidean_distance(start_pos, target_pos)
            total_battery_consumed_s += fly_s
            self._log(
                EventType.TRAVEL_COMPLETED,
                f"Arrived at building {target_id}",
                {"pos": target_pos, "battery_remaining_s": self.drone.state.battery_remaining_s},
            )

            self._log(
                EventType.SCAN_STARTED,
                f"Scanning building {target_id}",
                {"building_id": target_id},
            )
            scan_s = self.drone.scan_building(target_id)
            total_battery_consumed_s += scan_s
            self._log(
                EventType.SCAN_COMPLETED,
                f"Scan completed at building {target_id}",
                {"building_id": target_id, "battery_remaining_s": self.drone.state.battery_remaining_s},
            )

            inspection_counts[target_id] = inspection_counts.get(target_id, 0) + 1
            obs = self.camera.observe(
                building_id=target_id,
                inspection_number=inspection_counts[target_id],
                actual_occupied=self.world.is_occupied_truth(target_id),
            )
            rec = apply_observation(
                world=self.world,
                observation=obs,
                observation_time_s=self.drone.state.current_time_s,
                detection_prob=self.config.camera_detection_prob,
            )
            self.observation_records.append(rec)

            if obs.detected:
                self._log(
                    EventType.POSITIVE_OBSERVATION,
                    f"Positive observation at building {target_id}",
                    {"building_id": target_id},
                )
                self._log(
                    EventType.PROBABILITY_UPDATED,
                    f"Building {target_id} probability updated {rec.prior_p:.4f} -> {rec.posterior_p:.4f}",
                    {"building_id": target_id, "prior_p": rec.prior_p, "posterior_p": rec.posterior_p},
                )
                detection_times.append(self.drone.state.current_time_s)
                if self.drone.state.current_time_s <= target_belief.deadline + 1e-9:
                    found_before_deadline += 1
                    self._log(
                        EventType.PERSON_DETECTED,
                        f"Person detected before deadline at building {target_id}",
                        {"building_id": target_id, "deadline": target_belief.deadline},
                    )
                else:
                    late_detections += 1
                    self._log(
                        EventType.LATE_DETECTION,
                        f"Late detection after deadline at building {target_id}",
                        {"building_id": target_id, "deadline": target_belief.deadline},
                    )
            else:
                self._log(
                    EventType.NEGATIVE_OBSERVATION,
                    f"Negative observation at building {target_id}",
                    {"building_id": target_id},
                )
                self._log(
                    EventType.PROBABILITY_UPDATED,
                    f"Building {target_id} probability updated {rec.prior_p:.4f} -> {rec.posterior_p:.4f}",
                    {"building_id": target_id, "prior_p": rec.prior_p, "posterior_p": rec.posterior_p},
                )

        if not self.drone.is_at_base:
            start_pos = self.drone.position
            self._log(
                EventType.RETURN_INITIATED,
                "Returning to base at mission end",
                {"from_pos": start_pos},
            )
            ret_s = self.drone.return_to_base()
            total_distance_m += euclidean_distance(start_pos, self.config.base_position)
            total_battery_consumed_s += ret_s
            self._log(
                EventType.RETURN_COMPLETED,
                "Returned to base safely",
                {"battery_remaining_s": self.drone.state.battery_remaining_s},
            )

        self._log(
            EventType.MISSION_ENDED,
            "Mission ended",
            {
                "elapsed_time_s": self.drone.state.current_time_s,
                "alerts": {bid: st.value for bid, st in self.planner.alerts.items()},
            },
        )

        total_occupied = self.world.total_occupied_truth()
        total_found = found_before_deadline + late_detections
        avg_det = (sum(detection_times) / len(detection_times)) if detection_times else None
        returned_safely = (
            self.drone.is_at_base
            and self.drone.state.battery_remaining_s >= self.drone.reserve_battery_s - 1e-9
        )

        return MissionResult(
            planner_name=self.planner.name,
            seed=self.seed,
            mission_duration_s=self.drone.state.current_time_s,
            total_occupied=total_occupied,
            found_before_deadline=found_before_deadline,
            late_detections=late_detections,
            people_never_found=total_occupied - total_found,
            buildings_visited=len(inspection_counts),
            batteries_used=1 + len(self.drone.state.battery_swap_history),
            total_distance_m=total_distance_m,
            total_battery_consumed_s=total_battery_consumed_s,
            returned_safely=returned_safely,
            average_detection_time_s=avg_det,
            events=list(self.events),
            observation_records=list(self.observation_records),
        )


def run_mission(
    planner_name: str,
    seed: int,
    config: SimConfig = DEFAULT_CONFIG,
    rate_changes: Optional[Sequence[Tuple[float, float]]] = None,
) -> MissionResult:
    """Convenience function to generate a seeded world and run one complete mission."""
    world = generate_world(seed=seed, config=config)
    planner = create_planner(planner_name, config=config)
    sim = Simulator(
        world=world,
        planner=planner,
        seed=seed,
        config=config,
        rate_changes=rate_changes,
    )
    return sim.run()
