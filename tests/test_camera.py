"""Unit tests for camera.py (reproducibility, order independence, zero false positives)."""

import pytest

from camera import CameraObservation, CameraOutcomeTable, ObservationOutcome
from config import SimConfig


def test_camera_outcome_table_initializes() -> None:
    """Verify CameraOutcomeTable stores seed and config."""
    table = CameraOutcomeTable(seed=42)
    assert table.seed == 42
    assert table.config.camera_detection_prob == 0.8
    assert table.config.camera_false_positive_prob == 0.0


def test_zero_false_positives_for_unoccupied_buildings() -> None:
    """Verify unoccupied buildings never produce a positive observation when f=0."""
    table = CameraOutcomeTable(seed=123)
    for bid in range(50):
        for insp in range(1, 4):
            obs = table.observe(building_id=bid, inspection_number=insp, actual_occupied=False)
            assert obs.outcome == ObservationOutcome.NEGATIVE
            assert obs.detected is False


def test_positive_and_negative_observations_for_occupied_buildings() -> None:
    """Verify occupied buildings produce ~80% detections and include misses."""
    table = CameraOutcomeTable(seed=99)
    detections = [
        table.observe(building_id=bid, inspection_number=1, actual_occupied=True).detected
        for bid in range(200)
    ]
    rate = sum(detections) / len(detections)
    assert 0.70 <= rate <= 0.90
    assert any(detections) and not all(detections)


def test_reproducible_camera_results() -> None:
    """Verify identical (seed, building_id, inspection_number) yields identical outcomes."""
    t1 = CameraOutcomeTable(seed=777)
    t2 = CameraOutcomeTable(seed=777)
    for bid in range(30):
        for insp in (1, 2):
            assert t1.observe(bid, insp, True) == t2.observe(bid, insp, True)


def test_independence_from_inspection_order() -> None:
    """Verify visiting buildings in different orders produces identical per-building outcomes."""
    t_order_a = CameraOutcomeTable(seed=555)
    t_order_b = CameraOutcomeTable(seed=555)

    order_a = [0, 1, 2, 3, 4, 5]
    order_b = [5, 3, 1, 4, 0, 2]

    results_a = {bid: t_order_a.observe(bid, 1, True) for bid in order_a}
    results_b = {bid: t_order_b.observe(bid, 1, True) for bid in order_b}
    assert results_a == results_b


def test_camera_observation_does_not_expose_hidden_truth() -> None:
    """Verify CameraObservation contains only truth-free observation fields."""
    table = CameraOutcomeTable(seed=10)
    obs = table.observe(building_id=3, inspection_number=1, actual_occupied=True)
    assert isinstance(obs, CameraObservation)
    assert not hasattr(obs, "actual_occupied")


def test_invalid_camera_inputs_raise_value_error() -> None:
    """Verify invalid seeds, probabilities, building IDs, or inspection numbers fail."""
    with pytest.raises(ValueError):
        CameraOutcomeTable(seed=-1)
    with pytest.raises(ValueError):
        CameraOutcomeTable(seed=1, config=SimConfig(camera_detection_prob=1.2))
    table = CameraOutcomeTable(seed=1)
    with pytest.raises(ValueError):
        table.observe(building_id=-1, inspection_number=1, actual_occupied=True)
    with pytest.raises(ValueError):
        table.observe(building_id=0, inspection_number=0, actual_occupied=True)
