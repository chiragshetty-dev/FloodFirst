"""Tests for config.py defaults and immutability."""

from config import DEFAULT_CONFIG, SimConfig


def test_default_config_values() -> None:
    """Verify core defaults match the approved architecture."""
    cfg = SimConfig()
    assert cfg == DEFAULT_CONFIG
    assert cfg.base_position == (250.0, 250.0)
    assert cfg.grid_rows == 50
    assert cfg.grid_cols == 50
    assert cfg.cell_size_m == 10.0
    assert cfg.camera_detection_prob == 0.8
    assert cfg.mission_duration_s == 2400.0
