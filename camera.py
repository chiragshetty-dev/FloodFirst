"""Probabilistic camera model with reproducible per-building outcomes.

Camera outcomes are generated deterministically from the tuple
`(seed, building_id, inspection_number)` so that different planners visiting
buildings in different orders receive identical outcomes for equivalent scans.
"""

from dataclasses import dataclass
from enum import Enum
import numpy as np

from config import DEFAULT_CONFIG, SimConfig


class ObservationOutcome(str, Enum):
    """Possible camera observation outcomes."""

    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"


@dataclass(frozen=True)
class CameraObservation:
    """Truth-free camera observation returned to the simulator/belief updater."""

    building_id: int
    inspection_number: int
    outcome: ObservationOutcome

    @property
    def detected(self) -> bool:
        """Return True if the observation is positive."""
        return self.outcome == ObservationOutcome.POSITIVE


class CameraOutcomeTable:
    """Deterministic outcome source keyed by (seed, building_id, inspection_number)."""

    def __init__(self, seed: int, config: SimConfig = DEFAULT_CONFIG) -> None:
        if seed < 0:
            raise ValueError("seed must be non-negative.")
        if not (0.0 <= config.camera_detection_prob <= 1.0):
            raise ValueError("camera_detection_prob must be in [0.0, 1.0].")
        if not (0.0 <= config.camera_false_positive_prob <= 1.0):
            raise ValueError("camera_false_positive_prob must be in [0.0, 1.0].")

        self.seed = int(seed)
        self.config = config

    def _draw_uniform(self, building_id: int, inspection_number: int) -> float:
        """Generate a deterministic Uniform[0, 1) draw for (seed, building_id, inspection_number)."""
        if building_id < 0:
            raise ValueError("building_id must be non-negative.")
        if inspection_number < 1:
            raise ValueError("inspection_number must be >= 1.")

        seq = np.random.SeedSequence([self.seed, int(building_id), int(inspection_number)])
        rng = np.random.default_rng(seq)
        return float(rng.random())

    def observe(
        self,
        building_id: int,
        inspection_number: int,
        actual_occupied: bool,
    ) -> CameraObservation:
        """Generate a probabilistic observation without exposing `actual_occupied`.

        When `actual_occupied` is True, detects with probability `d`.
        When `actual_occupied` is False, detects with false-positive probability `f`
        (0.0 in the initial model).
        """
        u = self._draw_uniform(building_id, inspection_number)
        if actual_occupied:
            detected = u < self.config.camera_detection_prob
        else:
            detected = u < self.config.camera_false_positive_prob

        outcome = ObservationOutcome.POSITIVE if detected else ObservationOutcome.NEGATIVE
        return CameraObservation(
            building_id=int(building_id),
            inspection_number=int(inspection_number),
            outcome=outcome,
        )
