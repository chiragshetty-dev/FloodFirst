"""Unit tests for belief.py (Bayesian updates, boundaries, world integration)."""

import math
import pytest

from belief import apply_observation, bayesian_update
from camera import CameraObservation, ObservationOutcome
from config import SimConfig
from world import BuildingTruth, World


def _single_building_world(initial_p: float = 0.5, occupied: bool = True) -> World:
    cfg = SimConfig(num_buildings=1)
    b = BuildingTruth(
        building_id=0,
        row=10,
        col=10,
        x=105.0,
        y=105.0,
        ground_elevation=2.0,
        refuge_height=3.0,
        initial_p=initial_p,
        actual_occupied=occupied,
        deadline=1000.0,
    )
    return World(config=cfg, buildings_truth=[b])


def test_bayesian_update_numerical_example() -> None:
    """Verify p=0.5, d=0.8 after negative observation gives 0.1 / 0.6 ≈ 0.1667."""
    new_p = bayesian_update(prior_p=0.5, detection_prob=0.8, detected=False)
    assert math.isclose(new_p, 0.1 / 0.6, rel_tol=1e-12)
    assert new_p > 0.0


def test_repeated_negative_observations_decrease_monotonically() -> None:
    """Verify repeated negative scans lower probability without reaching zero."""
    p = 0.5
    history = [p]
    for _ in range(3):
        p = bayesian_update(prior_p=p, detection_prob=0.8, detected=False)
        history.append(p)

    assert history[1] < history[0]
    assert history[2] < history[1]
    assert history[3] < history[2]
    assert math.isclose(history[1], 1.0 / 6.0, rel_tol=1e-12)
    assert math.isclose(history[2], 1.0 / 26.0, rel_tol=1e-12)
    assert history[3] > 0.0


def test_positive_observation_updates_world_and_records_detection_time() -> None:
    """Verify positive scan marks found=True, inspected=True, current_p=1.0, and logs time."""
    world = _single_building_world(initial_p=0.5, occupied=True)
    obs = CameraObservation(building_id=0, inspection_number=1, outcome=ObservationOutcome.POSITIVE)
    rec = apply_observation(world, obs, observation_time_s=145.0, detection_prob=0.8)

    belief = world.get_building_belief(0)
    assert belief.found is True
    assert belief.inspected is True
    assert belief.current_p == 1.0
    assert rec.detected is True
    assert rec.detection_time_s == 145.0
    assert rec.posterior_p == 1.0


def test_negative_observation_retains_updated_probability_and_marks_inspected() -> None:
    """Verify negative scan updates and retains current_p and sets inspected=True."""
    world = _single_building_world(initial_p=0.5, occupied=False)
    obs = CameraObservation(building_id=0, inspection_number=1, outcome=ObservationOutcome.NEGATIVE)
    rec = apply_observation(world, obs, observation_time_s=80.0, detection_prob=0.8)

    belief = world.get_building_belief(0)
    assert belief.found is False
    assert belief.inspected is True
    assert math.isclose(belief.current_p, 1.0 / 6.0, rel_tol=1e-12)
    assert rec.detected is False
    assert rec.detection_time_s is None
    assert math.isclose(rec.posterior_p, 1.0 / 6.0, rel_tol=1e-12)


def test_probability_boundaries_and_invalid_inputs() -> None:
    """Verify edge cases p=0, p=1, d=0, d=1 and invalid probabilities."""
    assert bayesian_update(0.0, 0.8, detected=False) == 0.0
    assert bayesian_update(1.0, 0.8, detected=False) == 1.0
    assert bayesian_update(0.5, 0.0, detected=False) == 0.5
    assert bayesian_update(0.5, 1.0, detected=False) == 0.0
    assert bayesian_update(0.2, 0.8, detected=True) == 1.0

    with pytest.raises(ValueError):
        bayesian_update(1.0, 1.0, detected=False)
    with pytest.raises(ValueError):
        bayesian_update(-0.1, 0.8, detected=False)
    with pytest.raises(ValueError):
        bayesian_update(0.5, 1.1, detected=False)
