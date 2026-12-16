"""Comprehensive unit tests for world.py (grid, buildings, flood, truth separation)."""

import math
import numpy as np
import pytest

from config import SimConfig
from world import BuildingBelief, BuildingTruth, World, compute_deadline, generate_world


def test_grid_dimensions_and_elevations() -> None:
    """Verify 50x50 grid representing 500m x 500m at 10m resolution."""
    world = generate_world(seed=101)
    assert world.ground_elevation.shape == (50, 50)
    assert world.ground_elevation.dtype == np.float64
    g_min, g_max = world.config.ground_elevation_range
    assert np.all(world.ground_elevation >= g_min)
    assert np.all(world.ground_elevation <= g_max)


def test_valid_building_placement_and_unique_ids() -> None:
    """Verify building coordinates, unique cells, and unique IDs."""
    world = generate_world(seed=202)
    beliefs = world.get_planner_buildings()
    assert len(beliefs) == world.config.num_buildings

    ids = [b.building_id for b in beliefs]
    assert len(set(ids)) == len(ids)

    cells = [(b.row, b.col) for b in beliefs]
    assert len(set(cells)) == len(cells)

    for b in beliefs:
        assert 0 <= b.row < 50
        assert 0 <= b.col < 50
        assert math.isclose(b.x, (b.col + 0.5) * 10.0)
        assert math.isclose(b.y, (b.row + 0.5) * 10.0)
        assert math.isclose(b.ground_elevation, float(world.ground_elevation[b.row, b.col]))


def test_building_properties_within_configured_ranges() -> None:
    """Verify all building properties are initialized cleanly."""
    cfg = SimConfig(num_buildings=25)
    world = generate_world(seed=7, config=cfg)
    for b in world.get_planner_buildings():
        assert cfg.refuge_height_range[0] <= b.refuge_height <= cfg.refuge_height_range[1]
        assert cfg.initial_p_range[0] <= b.initial_p <= cfg.initial_p_range[1]
        assert b.current_p == b.initial_p
        assert b.found is False
        assert b.inspected is False
        assert b.deadline >= 0.0


def test_water_level_calculations() -> None:
    """Verify water_level(t) = W0 + k * t."""
    cfg = SimConfig(initial_water_level_m=1.5, water_rise_rate_m_per_s=0.002)
    world = World(config=cfg)
    assert math.isclose(world.water_level(0.0), 1.5)
    assert math.isclose(world.water_level(500.0), 2.5)
    assert math.isclose(world.water_level(2400.0), 6.3)


def test_deadline_worked_example_and_future_deadline() -> None:
    """Verify spec worked example: (1 + 3 - 0.5 - 2) / 0.005 = 300 s."""
    dl = compute_deadline(
        ground_elevation=1.0,
        refuge_height=3.0,
        safety_margin=0.5,
        water_level_ref=2.0,
        water_rise_rate=0.005,
        ref_time_s=0.0,
    )
    assert math.isclose(dl, 300.0)


def test_already_dangerous_building_has_non_negative_expired_deadline() -> None:
    """Verify buildings at or below threshold at init get deadline=0.0 and are expired."""
    cfg = SimConfig(
        num_buildings=1,
        initial_water_level_m=4.0,
        water_rise_rate_m_per_s=0.002,
        safety_margin_m=0.5,
    )
    building = BuildingTruth(
        building_id=0,
        row=10,
        col=10,
        x=105.0,
        y=105.0,
        ground_elevation=1.0,
        refuge_height=2.0,  # H = 1 + 2 - 0.5 = 2.5 <= 4.0
        initial_p=0.5,
        actual_occupied=True,
        deadline=compute_deadline(1.0, 2.0, 0.5, 4.0, 0.002, 0.0),
    )
    world = World(config=cfg, buildings_truth=[building])
    belief = world.get_building_belief(0)
    assert belief.deadline == 0.0
    assert world.is_building_expired(0, 0.0) is True


def test_zero_water_rise_rate() -> None:
    """Verify k=0 returns inf when safe and ref_time when already in danger."""
    safe_dl = compute_deadline(
        ground_elevation=2.0,
        refuge_height=3.0,
        safety_margin=0.5,
        water_level_ref=2.0,
        water_rise_rate=0.0,
        ref_time_s=0.0,
    )
    assert math.isinf(safe_dl)

    danger_dl = compute_deadline(
        ground_elevation=1.0,
        refuge_height=1.0,
        safety_margin=0.5,
        water_level_ref=2.0,
        water_rise_rate=0.0,
        ref_time_s=50.0,
    )
    assert danger_dl == 50.0


def test_mid_mission_rate_change_continues_from_current_water_level() -> None:
    """Verify updating k at t_change preserves current water level and updates deadlines."""
    cfg = SimConfig(
        num_buildings=1,
        initial_water_level_m=1.0,
        water_rise_rate_m_per_s=0.001,
        safety_margin_m=0.5,
    )
    # H = 2.0 + 2.5 - 0.5 = 4.0; initially deadline = (4.0 - 1.0) / 0.001 = 3000 s
    b = BuildingTruth(
        building_id=0,
        row=5,
        col=5,
        x=55.0,
        y=55.0,
        ground_elevation=2.0,
        refuge_height=2.5,
        initial_p=0.6,
        actual_occupied=False,
        deadline=compute_deadline(2.0, 2.5, 0.5, 1.0, 0.001, 0.0),
    )
    world = World(config=cfg, buildings_truth=[b])
    assert math.isclose(world.get_building_belief(0).deadline, 3000.0)

    # At t = 1000 s, water is 1.0 + 0.001*1000 = 2.0 m. Rate triples to 0.004 m/s.
    # Remaining height = 4.0 - 2.0 = 2.0 m -> 500 s more -> new deadline = 1500.0 s.
    world.update_water_rise_rate(new_rate_m_per_s=0.004, current_time_s=1000.0)
    assert math.isclose(world.water_level(1000.0), 2.0)
    assert math.isclose(world.water_level(1250.0), 3.0)
    assert math.isclose(world.get_building_belief(0).deadline, 1500.0)


def test_reproducible_village_generation() -> None:
    """Verify same seed produces identical villages and different seeds differ."""
    w1 = generate_world(seed=1234)
    w2 = generate_world(seed=1234)
    w3 = generate_world(seed=5678)

    assert np.array_equal(w1.ground_elevation, w2.ground_elevation)
    assert w1.get_planner_buildings() == w2.get_planner_buildings()
    for bid in range(w1.num_buildings):
        assert w1.is_occupied_truth(bid) == w2.is_occupied_truth(bid)

    assert not np.array_equal(w1.ground_elevation, w3.ground_elevation)


def test_hidden_truth_separation() -> None:
    """Verify planner-facing BuildingBelief never exposes actual_occupied."""
    world = generate_world(seed=99)
    beliefs = world.get_planner_buildings()
    assert len(beliefs) > 0
    for b in beliefs:
        assert isinstance(b, BuildingBelief)
        assert not hasattr(b, "actual_occupied")

    # Mutating a returned belief copy must not mutate internal World state
    beliefs[0].current_p = 0.0
    assert world.get_building_belief(0).current_p != 0.0


def test_invalid_parameters_raise_value_error() -> None:
    """Verify invalid world, flood, and deadline parameters raise ValueError."""
    with pytest.raises(ValueError):
        generate_world(seed=1, config=SimConfig(num_buildings=2501))
    with pytest.raises(ValueError):
        generate_world(seed=1, config=SimConfig(water_rise_rate_m_per_s=-0.01))
    with pytest.raises(ValueError):
        generate_world(seed=1, config=SimConfig(ground_elevation_range=(5.0, 1.0)))
    with pytest.raises(ValueError):
        generate_world(seed=1, config=SimConfig(initial_p_range=(0.8, 0.2)))
    with pytest.raises(ValueError):
        compute_deadline(1.0, 2.0, 0.5, 1.0, -0.1)
    with pytest.raises(ValueError):
        World().water_level(-1.0)
