"""Central configuration for the FloodFirst simulation.

All shared physical, flood, drone, camera, planner, and experiment constants
live here so no module hardcodes duplicate values.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SimConfig:
    """Immutable configuration container for FloodFirst."""

    # World & grid
    map_size_m: float = 500.0
    cell_size_m: float = 10.0
    grid_rows: int = 50
    grid_cols: int = 50
    num_buildings: int = 40
    ground_elevation_range: Tuple[float, float] = (0.0, 4.0)
    refuge_height_range: Tuple[float, float] = (2.0, 5.0)
    initial_p_range: Tuple[float, float] = (0.1, 0.9)

    # Flood model
    initial_water_level_m: float = 1.5
    water_rise_rate_m_per_s: float = 0.002
    safety_margin_m: float = 0.5

    # Drone model
    base_position: Tuple[float, float] = (250.0, 250.0)
    drone_speed_m_per_s: float = 10.0
    scan_duration_s: float = 20.0
    battery_capacity_s: float = 20.0 * 60.0
    battery_reserve_fraction: float = 0.20
    battery_swap_duration_s: float = 120.0
    mission_duration_s: float = 40.0 * 60.0

    # Camera model
    camera_detection_prob: float = 0.8
    camera_false_positive_prob: float = 0.0

    # Planner parameters
    urgency_scale_s: float = 300.0
    most_urgent_min_p: float = 0.05

    # Experiments
    default_num_eval_seeds: int = 500
    default_seed: int = 42


DEFAULT_CONFIG = SimConfig()
