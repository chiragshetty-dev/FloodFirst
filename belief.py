"""Bayesian belief updates for building occupancy probabilities.

Mathematical model (with zero false positives, f = 0):
Let `p` be the prior probability that a building contains stranded people,
and `d` be the camera's true-positive detection probability (`d = 0.8`).

1. Positive observation:
   Because there are no false alarms (`f = 0`), a positive detection means
   someone is certainly present: `new_p = 1.0`, and the building is marked found.

2. Negative observation:
   A negative scan does not rule out occupancy because the camera misses
   present occupants with probability `1 - d`. By Bayes' rule:

       P(occupied | negative)
           = P(negative | occupied) * P(occupied) / P(negative)
           = [p * (1 - d)] / [p * (1 - d) + (1 - p) * 1]
           = [p * (1 - d)] / [1 - p * d]

   Example (`p = 0.5`, `d = 0.8`):
       new_p = (0.5 * 0.2) / (1 - 0.5 * 0.8) = 0.1 / 0.6 ≈ 0.1667
"""

from dataclasses import dataclass
from typing import Optional

from camera import CameraObservation
from config import DEFAULT_CONFIG
from world import World


@dataclass(frozen=True)
class ObservationRecord:
    """Recorded belief-update event after a camera scan."""

    building_id: int
    inspection_number: int
    detected: bool
    prior_p: float
    posterior_p: float
    observation_time_s: float
    detection_time_s: Optional[float]


def bayesian_update(
    prior_p: float,
    detection_prob: float = DEFAULT_CONFIG.camera_detection_prob,
    detected: bool = False,
) -> float:
    """Update occupancy probability `prior_p` using Bayes' rule (f = 0).

    - On a positive observation (`detected=True`), returns `1.0`.
    - On a negative observation (`detected=False`), returns:
          `prior_p * (1 - detection_prob) / (1 - prior_p * detection_prob)`
    """
    if not (0.0 <= prior_p <= 1.0):
        raise ValueError(f"prior_p must be in [0.0, 1.0], got {prior_p}.")
    if not (0.0 <= detection_prob <= 1.0):
        raise ValueError(f"detection_prob must be in [0.0, 1.0], got {detection_prob}.")

    if detected:
        return 1.0

    if prior_p == 0.0:
        return 0.0

    denominator = 1.0 - prior_p * detection_prob
    if denominator == 0.0:
        raise ValueError("Negative observation is impossible when prior_p=1.0 and detection_prob=1.0.")

    return float((prior_p * (1.0 - detection_prob)) / denominator)


def apply_observation(
    world: World,
    observation: CameraObservation,
    observation_time_s: float,
    detection_prob: float = DEFAULT_CONFIG.camera_detection_prob,
) -> ObservationRecord:
    """Apply a `CameraObservation` to `world` belief state and return an `ObservationRecord`.

    In Version 1, every inspected building is marked `inspected=True` after its scan.
    On a positive observation, `found=True` and `detection_time_s` is recorded.
    On a negative observation, `current_p` is updated via Bayes' rule and retained.
    """
    if observation_time_s < 0.0:
        raise ValueError("observation_time_s cannot be negative.")

    belief = world.get_building_belief(observation.building_id)
    prior_p = belief.current_p
    posterior_p = bayesian_update(
        prior_p=prior_p,
        detection_prob=detection_prob,
        detected=observation.detected,
    )

    found = observation.detected
    detection_time_s = float(observation_time_s) if found else None

    world.set_building_belief(
        building_id=observation.building_id,
        current_p=posterior_p,
        inspected=True,
        found=found,
    )

    return ObservationRecord(
        building_id=observation.building_id,
        inspection_number=observation.inspection_number,
        detected=observation.detected,
        prior_p=prior_p,
        posterior_p=posterior_p,
        observation_time_s=float(observation_time_s),
        detection_time_s=detection_time_s,
    )
