"""Village map, buildings, flood water-level model, and hidden truth.

Maintains a strict separation between hidden occupancy truth (`BuildingTruth`)
and planner-visible belief state (`BuildingBelief`).
"""

from dataclasses import dataclass, replace
from typing import Dict, List
import math
import numpy as np

from config import DEFAULT_CONFIG, SimConfig


@dataclass
class BuildingTruth:
    """Simulator-only building record including hidden occupancy truth."""

    building_id: int
    row: int
    col: int
    x: float
    y: float
    ground_elevation: float
    refuge_height: float
    initial_p: float
    actual_occupied: bool
    deadline: float


@dataclass
class BuildingBelief:
    """Truth-free building record exposed to planners and the live UI."""

    building_id: int
    row: int
    col: int
    x: float
    y: float
    ground_elevation: float
    refuge_height: float
    initial_p: float
    current_p: float
    inspected: bool = False
    found: bool = False
    deadline: float = float("inf")


def validate_world_config(config: SimConfig) -> None:
    """Validate grid, building, and flood parameters in `SimConfig`."""
    if config.grid_rows <= 0 or config.grid_cols <= 0:
        raise ValueError("Grid dimensions must be positive.")
    if config.cell_size_m <= 0.0:
        raise ValueError("Cell size must be positive.")
    if not math.isclose(config.map_size_m, config.grid_rows * config.cell_size_m):
        raise ValueError("map_size_m must equal grid_rows * cell_size_m.")
    if config.grid_rows != config.grid_cols:
        raise ValueError("Village grid must be square (grid_rows == grid_cols).")

    total_cells = config.grid_rows * config.grid_cols
    if config.num_buildings < 0 or config.num_buildings > total_cells:
        raise ValueError(
            f"num_buildings must be between 0 and {total_cells}, got {config.num_buildings}."
        )

    g_min, g_max = config.ground_elevation_range
    if g_min > g_max:
        raise ValueError("ground_elevation_range minimum cannot exceed maximum.")

    r_min, r_max = config.refuge_height_range
    if r_min < 0.0 or r_min > r_max:
        raise ValueError("refuge_height_range must be non-negative with min <= max.")

    p_min, p_max = config.initial_p_range
    if p_min < 0.0 or p_max > 1.0 or p_min > p_max:
        raise ValueError("initial_p_range must lie within [0.0, 1.0] with min <= max.")

    if config.water_rise_rate_m_per_s < 0.0:
        raise ValueError("water_rise_rate_m_per_s cannot be negative.")
    if config.safety_margin_m < 0.0:
        raise ValueError("safety_margin_m cannot be negative.")


def compute_deadline(
    ground_elevation: float,
    refuge_height: float,
    safety_margin: float,
    water_level_ref: float,
    water_rise_rate: float,
    ref_time_s: float = 0.0,
) -> float:
    """Compute absolute danger deadline timestamp for a building.

    Refuge height is measured relative to `ground_elevation`.
    If the building is already at or below the danger threshold at `ref_time_s`,
    returns `ref_time_s` (never a negative deadline).
    If `water_rise_rate == 0.0` and the building is safe, returns `inf`.
    """
    if water_rise_rate < 0.0:
        raise ValueError("water_rise_rate cannot be negative.")
    if safety_margin < 0.0:
        raise ValueError("safety_margin cannot be negative.")

    threshold_elevation = ground_elevation + refuge_height - safety_margin
    if threshold_elevation <= water_level_ref:
        return float(ref_time_s)
    if water_rise_rate == 0.0:
        return float("inf")
    return float(ref_time_s + (threshold_elevation - water_level_ref) / water_rise_rate)


class World:
    """Simulated flooded village environment with truth/belief separation."""

    def __init__(
        self,
        config: SimConfig = DEFAULT_CONFIG,
        ground_elevation: np.ndarray | None = None,
        buildings_truth: List[BuildingTruth] | None = None,
    ) -> None:
        validate_world_config(config)
        self.config = config
        self.ref_time_s: float = 0.0
        self.ref_water_level_m: float = config.initial_water_level_m
        self.water_rise_rate_m_per_s: float = config.water_rise_rate_m_per_s

        if ground_elevation is None:
            self.ground_elevation = np.zeros(
                (config.grid_rows, config.grid_cols), dtype=np.float64
            )
        else:
            arr = np.asarray(ground_elevation, dtype=np.float64)
            expected_shape = (config.grid_rows, config.grid_cols)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"ground_elevation must have shape {expected_shape}, got {arr.shape}."
                )
            self.ground_elevation = arr.copy()

        self._truth_by_id: Dict[int, BuildingTruth] = {}
        self._belief_by_id: Dict[int, BuildingBelief] = {}

        if buildings_truth is not None:
            for b in buildings_truth:
                self._register_building(b)

    def _register_building(self, building: BuildingTruth) -> None:
        """Store a building in separated truth and belief tables."""
        if building.building_id in self._truth_by_id:
            raise ValueError(f"Duplicate building_id: {building.building_id}")
        if not (0 <= building.row < self.config.grid_rows and 0 <= building.col < self.config.grid_cols):
            raise ValueError(
                f"Building {building.building_id} grid position ({building.row}, {building.col}) out of bounds."
            )

        self._truth_by_id[building.building_id] = building
        self._belief_by_id[building.building_id] = BuildingBelief(
            building_id=building.building_id,
            row=building.row,
            col=building.col,
            x=building.x,
            y=building.y,
            ground_elevation=building.ground_elevation,
            refuge_height=building.refuge_height,
            initial_p=building.initial_p,
            current_p=building.initial_p,
            inspected=False,
            found=False,
            deadline=building.deadline,
        )

    @property
    def num_buildings(self) -> int:
        """Return total number of buildings in the village."""
        return len(self._truth_by_id)

    def water_level(self, time_s: float) -> float:
        """Return water level at `time_s` using the piecewise linear flood model."""
        if time_s < 0.0:
            raise ValueError("time_s cannot be negative.")
        if time_s < self.ref_time_s:
            raise ValueError("time_s cannot precede the active flood reference time.")
        return float(
            self.ref_water_level_m + self.water_rise_rate_m_per_s * (time_s - self.ref_time_s)
        )

    def is_building_expired(self, building_id: int, time_s: float) -> bool:
        """Return True if the building's danger threshold has been reached by `time_s`."""
        belief = self._belief_by_id[building_id]
        threshold = belief.ground_elevation + belief.refuge_height - self.config.safety_margin_m
        return threshold <= self.water_level(time_s)

    def update_water_rise_rate(self, new_rate_m_per_s: float, current_time_s: float) -> None:
        """Update flood rise rate at `current_time_s` and recalculate all deadlines."""
        if new_rate_m_per_s < 0.0:
            raise ValueError("new_rate_m_per_s cannot be negative.")
        if current_time_s < self.ref_time_s:
            raise ValueError("current_time_s cannot precede previous reference time.")

        current_water = self.water_level(current_time_s)
        self.ref_time_s = float(current_time_s)
        self.ref_water_level_m = current_water
        self.water_rise_rate_m_per_s = float(new_rate_m_per_s)

        for bid, truth in self._truth_by_id.items():
            new_deadline = compute_deadline(
                ground_elevation=truth.ground_elevation,
                refuge_height=truth.refuge_height,
                safety_margin=self.config.safety_margin_m,
                water_level_ref=self.ref_water_level_m,
                water_rise_rate=self.water_rise_rate_m_per_s,
                ref_time_s=self.ref_time_s,
            )
            truth.deadline = new_deadline
            self._belief_by_id[bid].deadline = new_deadline

    def get_planner_buildings(self) -> List[BuildingBelief]:
        """Return deep-copied truth-free building beliefs for planners/UI."""
        return [replace(self._belief_by_id[bid]) for bid in sorted(self._belief_by_id)]

    def get_building_belief(self, building_id: int) -> BuildingBelief:
        """Return a copy of a single building's truth-free belief record."""
        return replace(self._belief_by_id[building_id])

    def set_building_belief(
        self,
        building_id: int,
        current_p: float,
        inspected: bool,
        found: bool,
    ) -> None:
        """Update a building's belief state after a simulated camera observation."""
        if not (0.0 <= current_p <= 1.0):
            raise ValueError("current_p must be in [0.0, 1.0].")
        belief = self._belief_by_id[building_id]
        belief.current_p = float(current_p)
        belief.inspected = bool(inspected)
        belief.found = bool(found)

    def is_occupied_truth(self, building_id: int) -> bool:
        """Simulator-only accessor for hidden occupancy truth. Never call from planners."""
        return self._truth_by_id[building_id].actual_occupied

    def total_occupied_truth(self) -> int:
        """Simulator-only count of buildings with stranded people."""
        return sum(1 for b in self._truth_by_id.values() if b.actual_occupied)

    @classmethod
    def generate(cls, seed: int, config: SimConfig = DEFAULT_CONFIG) -> "World":
        """Generate a reproducible random flooded village from `seed`."""
        validate_world_config(config)
        rng = np.random.default_rng(seed)

        g_min, g_max = config.ground_elevation_range
        ground_elevation = rng.uniform(
            g_min, g_max, size=(config.grid_rows, config.grid_cols)
        )

        total_cells = config.grid_rows * config.grid_cols
        chosen_flat = rng.choice(total_cells, size=config.num_buildings, replace=False)
        chosen_flat.sort()

        r_min, r_max = config.refuge_height_range
        p_min, p_max = config.initial_p_range

        buildings: List[BuildingTruth] = []
        for building_id, flat_idx in enumerate(chosen_flat):
            row = int(flat_idx // config.grid_cols)
            col = int(flat_idx % config.grid_cols)
            x = (col + 0.5) * config.cell_size_m
            y = (row + 0.5) * config.cell_size_m
            g_elev = float(ground_elevation[row, col])
            refuge_h = float(rng.uniform(r_min, r_max))
            init_p = float(rng.uniform(p_min, p_max))
            occupied = bool(rng.random() < init_p)
            deadline = compute_deadline(
                ground_elevation=g_elev,
                refuge_height=refuge_h,
                safety_margin=config.safety_margin_m,
                water_level_ref=config.initial_water_level_m,
                water_rise_rate=config.water_rise_rate_m_per_s,
                ref_time_s=0.0,
            )
            buildings.append(
                BuildingTruth(
                    building_id=building_id,
                    row=row,
                    col=col,
                    x=x,
                    y=y,
                    ground_elevation=g_elev,
                    refuge_height=refuge_h,
                    initial_p=init_p,
                    actual_occupied=occupied,
                    deadline=deadline,
                )
            )

        return cls(
            config=config,
            ground_elevation=ground_elevation,
            buildings_truth=buildings,
        )


def generate_world(seed: int, config: SimConfig = DEFAULT_CONFIG) -> World:
    """Convenience wrapper to generate a seeded `World`."""
    return World.generate(seed=seed, config=config)
