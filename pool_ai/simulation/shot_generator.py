"""Generate candidate shots as (angle, power) pairs."""

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from pool_ai import config


@dataclass
class ShotCandidate:
    angle_deg: float
    power: float
    velocity: np.ndarray   # pre-computed velocity vector


def generate_shot_grid(
    angle_step: float = config.ANGLE_STEP_DEG,
    power_levels: Optional[List[float]] = None,
) -> List[ShotCandidate]:
    """
    Primary shot grid: 360° / angle_step × len(power_levels) candidates.

    Default: 360 angles × 3 powers = 1,080 candidates.
    Bank shots are discovered automatically — the physics simulation handles
    wall reflections without any special-casing here.
    """
    if power_levels is None:
        power_levels = config.POWER_LEVELS

    candidates = []
    angle = 0.0
    while angle < 360.0:
        for power in power_levels:
            candidates.append(ShotCandidate(
                angle_deg=angle,
                power=power,
                velocity=angle_to_velocity(angle, power),
            ))
        angle += angle_step

    return candidates


def generate_fine_grid(
    centre_angle: float,
    half_width: float = config.MARGIN_SEARCH_WIDTH,
    fine_step: float = config.ANGLE_FINE_STEP_DEG,
    power: Optional[float] = None,
) -> List[ShotCandidate]:
    """
    Dense angle grid around a successful angle for margin-of-error computation.

    centre_angle: the known-successful angle (degrees)
    half_width:   search ±half_width degrees around centre
    fine_step:    resolution of fine search
    """
    if power is None:
        power = config.POWER_LEVELS[1]  # medium power default

    candidates = []
    angle = centre_angle - half_width
    while angle <= centre_angle + half_width:
        candidates.append(ShotCandidate(
            angle_deg=angle,
            power=power,
            velocity=angle_to_velocity(angle, power),
        ))
        angle += fine_step

    return candidates


def angle_to_velocity(angle_deg: float, power: float) -> np.ndarray:
    """
    Convert (angle_deg, power) → velocity vector.

    Angle 0° = rightward (+x), 90° = downward (+y), matching Pygame/screen coords.
    """
    rad = math.radians(angle_deg)
    return np.array([math.cos(rad) * power, math.sin(rad) * power], dtype=np.float64)
