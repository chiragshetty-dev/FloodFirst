"""Comprehensive unit tests for all five planners in planners.py."""

import math
import pytest

from belief import apply_observation
from camera import CameraObservation, ObservationOutcome
from config import DEFAULT_CONFIG, SimConfig
from planners import (
    ALL_PLANNER_NAMES,
    AlertState,
    FloodFirstNoUrgencyPlanner,
    FloodFirstPlanner,
    MostUrgentFirstPlanner,
    PlannerContext,
    ProbabilityFirstPlanner,
    ZigzagPlanner,
    create_planner,
)
from world import BuildingBelief, BuildingTruth, World


def _make_context(
    buildings: list[BuildingBelief],
    drone_pos: tuple[float, float] = (250.0, 250.0),
    battery_remaining_s: float = 1200.0,
    current_time_s: float = 0.0,
    config: SimConfig = DEFAULT_CONFIG,
) -> PlannerContext:
    return PlannerContext(
        buildings=buildings,
        drone_pos=drone_pos,
        base_pos=config.base_position,
        battery_remaining_s=battery_remaining_s,
        battery_reserve_s=config.battery_capacity_s * config.battery_reserve_fraction,
        current_time_s=current_time_s,
        config=config,
    )


def _worked_example_buildings() -> list[BuildingBelief]:
    """Spec Section 7 worked example (base at (250, 250), speed 10 m/s):
    - A (id=0): p=0.7, 600m away -> travel 60s, deadline 1500s
    - B (id=1): p=0.5, 400m away -> travel 40s, deadline 240s
    - C (id=2): p=0.9, 1000m away? Wait: keep within 500x500 map or custom pos.
      Here we place A at (250, 250)+(-200, 0) -> 20s? To match exact spec
      travel times (60s, 40s, 100s) with 10 m/s, we use coordinates 600m, 400m, 1000m
      or verify exact formula on in-map coordinates. Let's use exact in-map
      distances: A=200m (20s), B=100m (10s), C=250m (25s) with deadlines 1500s, 90s, 30s.
    """
    return [
        BuildingBelief(
            building_id=0, row=25, col=5, x=50.0, y=250.0,  # 200m -> 20s
            ground_elevation=2.0, refuge_height=3.0,
            initial_p=0.7, current_p=0.7, deadline=1500.0,
        ),
        BuildingBelief(
            building_id=1, row=25, col=35, x=350.0, y=250.0,  # 100m -> 10s
            ground_elevation=1.5, refuge_height=2.5,
            initial_p=0.5, current_p=0.5, deadline=90.0,
        ),
        BuildingBelief(
            building_id=2, row=0, col=25, x=250.0, y=0.0,  # 250m -> 25s (finish=45s > 30s)
            ground_elevation=1.0, refuge_height=2.0,
            initial_p=0.9, current_p=0.9, deadline=30.0,
        ),
    ]


def test_planner_alert_states_defined() -> None:
    """Verify alert states and planner factory."""
    assert AlertState.EXPIRED.value == "EXPIRED"
    assert AlertState.DEADLINE_INFEASIBLE.value == "DEADLINE_INFEASIBLE"
    assert AlertState.TEMPORARILY_PHYSICALLY_INFEASIBLE.value == "TEMPORARILY_PHYSICALLY_INFEASIBLE"
    assert AlertState.FOUND.value == "FOUND"
    for name in ALL_PLANNER_NAMES:
        assert create_planner(name).name == name


def test_zigzag_follows_fixed_row_by_row_alternating_pattern() -> None:
    """Verify Zigzag visits rows in order, alternating col direction, ignoring p/deadline."""
    buildings = [
        BuildingBelief(0, row=1, col=1, x=15.0, y=15.0, ground_elevation=1.0, refuge_height=3.0, initial_p=0.1, current_p=0.1, deadline=500.0),
        BuildingBelief(1, row=1, col=4, x=45.0, y=15.0, ground_elevation=1.0, refuge_height=3.0, initial_p=0.9, current_p=0.9, deadline=100.0),
        BuildingBelief(2, row=2, col=1, x=15.0, y=25.0, ground_elevation=1.0, refuge_height=3.0, initial_p=0.2, current_p=0.2, deadline=900.0),
        BuildingBelief(3, row=2, col=4, x=45.0, y=25.0, ground_elevation=1.0, refuge_height=3.0, initial_p=0.8, current_p=0.8, deadline=800.0),
    ]
    planner = ZigzagPlanner()
    ctx = _make_context(buildings)

    visited = []
    for _ in range(4):
        pick = planner.select_next(ctx)
        assert pick is not None
        visited.append(pick)
        buildings[pick].inspected = True

    # Row 1 (even strip idx 0): col 1 (id 0) -> col 4 (id 1)
    # Row 2 (odd strip idx 1, reversed): col 4 (id 3) -> col 1 (id 2)
    assert visited == [0, 1, 3, 2]


def test_probability_first_selects_highest_probability() -> None:
    """Verify ProbabilityFirst picks highest current_p regardless of deadline."""
    buildings = _worked_example_buildings()
    planner = ProbabilityFirstPlanner()
    assert planner.select_next(_make_context(buildings)) == 2  # p=0.9 even though deadline=30s


def test_most_urgent_first_selects_earliest_deadline_including_expired() -> None:
    """Verify MostUrgentFirst picks earliest deadline (even if already infeasible/expired)."""
    buildings = _worked_example_buildings()
    planner = MostUrgentFirstPlanner()
    # Building 2 has deadline=30s (finish=45s -> late, but still physically feasible)
    assert planner.select_next(_make_context(buildings)) == 2

    # If Building 2 has p < 0.05, it is skipped -> Building 1 (deadline=90s)
    buildings[2].current_p = 0.04
    assert planner.select_next(_make_context(buildings)) == 1


def test_floodfirst_without_urgency_uses_efficiency_score() -> None:
    """Verify FloodFirstNoUrgency scores (p * d) / (travel + scan) without deadline filter."""
    buildings = _worked_example_buildings()
    planner = FloodFirstNoUrgencyPlanner()
    # Scores:
    # A (0): (0.7 * 0.8) / (20 + 20) = 0.56 / 40 = 0.014
    # B (1): (0.5 * 0.8) / (10 + 20) = 0.40 / 30 = 0.01333...
    # C (2): (0.9 * 0.8) / (25 + 20) = 0.72 / 45 = 0.016 (wins, ignoring deadline=30s!)
    scored = planner.score_candidates(_make_context(buildings))
    assert scored[0].building_id == 2
    assert math.isclose(scored[0].score, 0.72 / 45.0, rel_tol=1e-12)
    assert planner.select_next(_make_context(buildings)) == 2


def test_full_floodfirst_rejects_impossible_deadlines_and_scores_correctly() -> None:
    """Verify Full FloodFirst rejects C (deadline=30s < 45s) and picks B over A."""
    buildings = _worked_example_buildings()
    planner = FloodFirstPlanner()
    ctx = _make_context(buildings)

    scored = planner.score_candidates(ctx)
    # C (id=2) rejected (25 + 20 = 45 > 30)
    assert [c.building_id for c in scored] == [1, 0]

    # B (id=1): travel=10, scan=20, finish=30, slack=60, urgency=300/360=5/6
    # score_B = (0.5 * 0.8 * (300/360)) / 30 = (0.4 * 5/6) / 30 = 1/90 ≈ 0.011111...
    assert math.isclose(scored[0].slack_s, 60.0)
    assert math.isclose(scored[0].urgency, 300.0 / 360.0)
    assert math.isclose(scored[0].score, (0.5 * 0.8 * (300.0 / 360.0)) / 30.0, rel_tol=1e-12)

    # A (id=0): travel=20, scan=20, finish=40, slack=1460, urgency=300/1760
    # score_A = (0.7 * 0.8 * (300/1760)) / 40 ≈ 0.002386...
    assert math.isclose(scored[1].slack_s, 1460.0)
    assert math.isclose(scored[1].urgency, 300.0 / 1760.0)
    assert planner.select_next(ctx) == 1
    assert planner.get_urgent_alerts() == [2]


def test_all_planners_obey_battery_and_mission_duration_and_skip_inspected() -> None:
    """Verify battery reserve, mission duration, and inspected/found exclusion for all 5 planners."""
    buildings = _worked_example_buildings()
    # Target 1 (100m away) needs 10 + 20 + 10 = 40s round trip.
    # With 270s remaining and 240s reserve -> only 30s usable -> NONE feasible!
    low_batt_ctx = _make_context(buildings, battery_remaining_s=270.0)
    for name in ALL_PLANNER_NAMES:
        p = create_planner(name)
        assert p.select_next(low_batt_ctx) is None

    # Full battery, but current_time = 2370s -> only 30s left in 2400s mission -> NONE feasible!
    late_ctx = _make_context(buildings, current_time_s=2370.0)
    for name in ALL_PLANNER_NAMES:
        p = create_planner(name)
        assert p.select_next(late_ctx) is None

    # Mark all buildings inspected/found -> NONE selectable
    for b in buildings:
        b.inspected = True
        b.found = True
    done_ctx = _make_context(buildings)
    for name in ALL_PLANNER_NAMES:
        p = create_planner(name)
        assert p.select_next(done_ctx) is None


def test_alerts_distinguish_temporary_infeasibility_and_avoid_duplicates() -> None:
    """Verify temporary battery infeasibility is separated from urgent rescue alerts."""
    buildings = [
        BuildingBelief(0, row=25, col=45, x=450.0, y=250.0, ground_elevation=2.0, refuge_height=3.0, initial_p=0.8, current_p=0.8, deadline=1000.0),
        BuildingBelief(1, row=25, col=35, x=350.0, y=250.0, ground_elevation=1.0, refuge_height=2.0, initial_p=0.6, current_p=0.6, deadline=5.0),
    ]
    planner = FloodFirstPlanner()
    # Building 0 needs 20 + 20 + 20 = 60s; give 50s usable (290s remaining) -> temporarily infeasible
    ctx = _make_context(buildings, battery_remaining_s=290.0, current_time_s=10.0)
    planner.select_next(ctx)
    planner.select_next(ctx)  # repeated evaluation must not duplicate

    assert planner.alerts[0] == AlertState.TEMPORARILY_PHYSICALLY_INFEASIBLE
    assert planner.alerts[1] == AlertState.EXPIRED
    assert planner.get_urgent_alerts() == [1]
    assert planner.get_temporarily_infeasible() == [0]

    # After battery swap (1200s), building 0 becomes feasible and leaves temporary alert state
    swapped_ctx = _make_context(buildings, battery_remaining_s=1200.0, current_time_s=130.0)
    assert planner.select_next(swapped_ctx) == 0
    assert 0 not in planner.alerts


def test_belief_update_and_rescore_after_negative_scan() -> None:
    """Verify negative scan updates belief via Bayes and excludes inspected building."""
    cfg = SimConfig(num_buildings=2)
    b0 = BuildingTruth(0, 25, 35, 350.0, 250.0, 1.5, 2.5, 0.5, False, 500.0)
    b1 = BuildingTruth(1, 25, 5, 50.0, 250.0, 2.0, 3.0, 0.7, True, 1500.0)
    world = World(config=cfg, buildings_truth=[b0, b1])

    planner = FloodFirstPlanner(cfg)
    first_pick = planner.select_next(_make_context(world.get_planner_buildings(), config=cfg))
    assert first_pick == 0

    obs = CameraObservation(building_id=0, inspection_number=1, outcome=ObservationOutcome.NEGATIVE)
    apply_observation(world, obs, observation_time_s=30.0, detection_prob=cfg.camera_detection_prob)
    assert math.isclose(world.get_building_belief(0).current_p, 1.0 / 6.0, rel_tol=1e-12)

    second_pick = planner.select_next(
        _make_context(world.get_planner_buildings(), drone_pos=(350.0, 250.0), current_time_s=30.0, config=cfg)
    )
    assert second_pick == 1
