"""Comprehensive unit tests for drone.py (kinematics, battery, reserve, swaps)."""

import math
import pytest

from config import SimConfig
from drone import Drone, DroneStatus, compute_travel_time, euclidean_distance


def test_drone_initializes_at_base() -> None:
    """Verify Drone starts at configured base with full battery and 20% reserve."""
    drone = Drone()
    assert drone.position == (250.0, 250.0)
    assert drone.is_at_base is True
    assert drone.state.battery_remaining_s == 1200.0
    assert drone.state.battery_capacity_s == 1200.0
    assert drone.reserve_battery_s == 240.0
    assert drone.max_usable_battery_s == 960.0
    assert drone.available_usable_battery_s == 960.0
    assert drone.state.current_time_s == 0.0
    assert drone.state.status == DroneStatus.IDLE_AT_BASE
    assert drone.state.current_target is None
    assert drone.state.flight_history == []
    assert drone.state.battery_swap_history == []


def test_euclidean_distance_and_travel_time() -> None:
    """Verify 3-4-5 triangle Euclidean distance and travel time at 10 m/s."""
    dist = euclidean_distance((250.0, 250.0), (280.0, 290.0))
    assert math.isclose(dist, 50.0)
    t = compute_travel_time((250.0, 250.0), (280.0, 290.0), speed_m_per_s=10.0)
    assert math.isclose(t, 5.0)
    assert math.isclose(Drone().travel_time((250.0, 250.0), (280.0, 290.0)), 5.0)


def test_battery_consumption_flight_hover_and_scan() -> None:
    """Verify flight, hovering, and scanning consume battery at 1 s per second."""
    drone = Drone()
    drone.fly_to((350.0, 250.0), target_id=1)  # 100 m -> 10 s
    assert drone.position == (350.0, 250.0)
    assert math.isclose(drone.state.current_time_s, 10.0)
    assert math.isclose(drone.state.battery_remaining_s, 1190.0)

    drone.scan_building(target_id=1)  # 20 s
    assert math.isclose(drone.state.current_time_s, 30.0)
    assert math.isclose(drone.state.battery_remaining_s, 1170.0)

    drone.hover(5.0)  # 5 s hovering at same rate as flying
    assert math.isclose(drone.state.current_time_s, 35.0)
    assert math.isclose(drone.state.battery_remaining_s, 1165.0)
    assert len(drone.state.flight_history) == 3


def test_outbound_scan_and_return_energy_feasibility() -> None:
    """Verify feasibility accounts for outbound + scan + return without breaching reserve."""
    drone = Drone()
    # Target at (450, 250): 200m from base -> 20s out + 20s scan + 20s back = 60s
    res = drone.check_feasibility((450.0, 250.0))
    assert math.isclose(res.outbound_time_s, 20.0)
    assert math.isclose(res.scan_time_s, 20.0)
    assert math.isclose(res.return_time_s, 20.0)
    assert math.isclose(res.total_energy_needed_s, 60.0)
    assert res.is_feasible is True

    # Drain usable battery so only 59s usable remains (battery = 240 + 59 = 299s)
    drone.state.battery_remaining_s = 299.0
    assert drone.is_battery_feasible((450.0, 250.0)) is False

    # With 60s usable (battery = 300s), it is feasible and return leaves >= 240s reserve
    drone.state.battery_remaining_s = 300.0
    assert drone.is_battery_feasible((450.0, 250.0)) is True
    drone.fly_to((450.0, 250.0), target_id=2)
    drone.scan_building(target_id=2)
    drone.return_to_base()
    assert drone.is_at_base is True
    assert math.isclose(drone.state.battery_remaining_s, 240.0)


def test_battery_reserve_cannot_be_consumed() -> None:
    """Verify drone refuses operations that would consume protected 20% reserve."""
    drone = Drone()
    drone.state.battery_remaining_s = 250.0  # only 10s above 240s reserve
    with pytest.raises(ValueError):
        drone.hover(15.0)


def test_battery_replacement_resets_energy_and_advances_time() -> None:
    """Verify battery swap takes 120s, resets battery to 1200s, and logs history."""
    drone = Drone()
    drone.fly_to((350.0, 250.0), target_id=1)
    drone.scan_building(target_id=1)
    drone.return_to_base()
    battery_before = drone.state.battery_remaining_s
    time_before = drone.state.current_time_s

    assert drone.can_replace_battery() is True
    swapped = drone.replace_battery()
    assert swapped is True
    assert math.isclose(drone.state.current_time_s, time_before + 120.0)
    assert math.isclose(drone.state.battery_remaining_s, 1200.0)
    assert len(drone.state.battery_swap_history) == 1
    assert math.isclose(drone.state.battery_swap_history[0].battery_before_s, battery_before)


def test_mission_duration_independent_of_battery() -> None:
    """Verify sufficient battery still fails if mission time cannot fit round trip."""
    drone = Drone()
    # Full battery (960s usable), but only 50s left in 2400s mission
    drone.state.current_time_s = 2350.0
    # Target 200m away needs 20s + 20s + 20s = 60s
    res = drone.check_feasibility((450.0, 250.0))
    assert res.battery_feasible is True
    assert res.mission_time_feasible is False
    assert res.is_feasible is False


def test_battery_replacement_blocked_when_insufficient_mission_time() -> None:
    """Verify swap is refused if current_time + 120s >= 2400s."""
    drone = Drone()
    drone.state.current_time_s = 2280.0
    assert drone.can_replace_battery() is False
    assert drone.replace_battery() is False
    assert drone.state.status == DroneStatus.MISSION_COMPLETE


def test_edge_cases_and_invalid_inputs() -> None:
    """Verify zero-distance trips, away-from-base swap error, and invalid configs."""
    drone = Drone()
    # Zero-distance at base: 0s out + 20s scan + 0s back = 20s
    res = drone.check_feasibility((250.0, 250.0))
    assert math.isclose(res.total_energy_needed_s, 20.0)

    drone.fly_to((300.0, 250.0), target_id=0)
    with pytest.raises(ValueError):
        drone.replace_battery()

    with pytest.raises(ValueError):
        Drone(SimConfig(drone_speed_m_per_s=0.0))
    with pytest.raises(ValueError):
        Drone(SimConfig(battery_reserve_fraction=1.0))
    with pytest.raises(ValueError):
        compute_travel_time((0.0, 0.0), (10.0, 0.0), speed_m_per_s=-5.0)
