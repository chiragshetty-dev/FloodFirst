"""Integration tests for simulate.py and headless CLI execution."""

import math
import pytest

import main
from planners import ALL_PLANNER_NAMES, BasePlanner
from simulate import EventType, MissionResult, Simulator, run_mission
from world import World


def test_simulator_initializes() -> None:
    """Verify Simulator and MissionResult initialize cleanly."""
    sim = Simulator(world=World(), planner=BasePlanner(), seed=1)
    assert sim.seed == 1
    result = MissionResult(planner_name="base", seed=1)
    assert result.found_before_deadline == 0


@pytest.mark.parametrize("planner_name", ALL_PLANNER_NAMES)
def test_complete_mission_invariants_for_all_planners(planner_name: str) -> None:
    """Run a full 40-minute mission for each planner and verify all invariants."""
    result = run_mission(planner_name=planner_name, seed=42)

    assert result.planner_name == planner_name
    assert result.seed == 42
    assert result.returned_safely is True
    assert result.mission_duration_s <= 2400.0 + 1e-9
    assert result.batteries_used >= 1
    assert result.buildings_visited > 0
    assert (
        result.found_before_deadline + result.late_detections + result.people_never_found
        == result.total_occupied
    )

    # Verify non-decreasing valid timestamps and proper start/end events
    assert result.events[0].event_type == EventType.MISSION_STARTED
    assert result.events[-1].event_type == EventType.MISSION_ENDED
    prev_t = -1.0
    for ev in result.events:
        assert ev.time_s >= prev_t - 1e-9
        assert ev.time_s <= 2400.0 + 1e-9
        prev_t = ev.time_s

    # Verify no duplicate detections or invalid probabilities
    detected_ids = [r.building_id for r in result.observation_records if r.detected]
    assert len(detected_ids) == len(set(detected_ids))
    for r in result.observation_records:
        assert 0.0 <= r.prior_p <= 1.0
        assert 0.0 <= r.posterior_p <= 1.0

    # Verify battery is never replaced consecutively without a sortie
    swap_indices = [
        i for i, e in enumerate(result.events) if e.event_type == EventType.BATTERY_REPLACED
    ]
    for a, b in zip(swap_indices, swap_indices[1:]):
        between = {e.event_type for e in result.events[a + 1 : b]}
        assert EventType.DRONE_LAUNCHED in between


def test_mission_reproducibility_with_identical_seeds() -> None:
    """Verify running the same planner and seed twice produces identical results."""
    r1 = run_mission(planner_name="floodfirst", seed=77)
    r2 = run_mission(planner_name="floodfirst", seed=77)

    assert r1.found_before_deadline == r2.found_before_deadline
    assert r1.late_detections == r2.late_detections
    assert r1.buildings_visited == r2.buildings_visited
    assert math.isclose(r1.total_distance_m, r2.total_distance_m)
    assert math.isclose(r1.total_battery_consumed_s, r2.total_battery_consumed_s)
    assert [(e.time_s, e.event_type) for e in r1.events] == [
        (e.time_s, e.event_type) for e in r2.events
    ]


def test_midflight_water_rate_change_triggers_replan() -> None:
    """Verify mid-flight k change emits WATER_RATE_CHANGED and keeps drone safe."""
    result = run_mission(
        planner_name="floodfirst",
        seed=42,
        rate_changes=[(50.0, 0.01)],
    )
    assert any(ev.event_type == EventType.WATER_RATE_CHANGED for ev in result.events)
    assert result.returned_safely is True


def test_cli_headless_mission_runs_without_pygame(capsys) -> None:
    """Verify CLI --run-mission executes cleanly without opening a Pygame window."""
    code = main.main(["--run-mission", "--planner", "floodfirst", "--seed", "42"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Planner=floodfirst" in out
    assert "SafeReturn=True" in out
