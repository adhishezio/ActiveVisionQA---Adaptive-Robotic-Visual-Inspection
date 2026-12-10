"""Deterministic camera-goal sampling; every goal still needs motion planning."""

import math

from .geometry import optical_look_at
from .models import Viewpoint


def camera_candidates(positions, target, frame: str, mode: str = "fixed",
                      radius: float = .34) -> tuple[Viewpoint, ...]:
    """Keep the registered initial goals and optionally sample a hemisphere.

    Coordinates are world meters. Sampling establishes neither visibility nor
    robot reachability. Quantized duplicate positions are removed in order.
    """
    points = list(positions)
    if mode == "hemisphere":
        for elevation in (50., 65.):
            angle = math.radians(elevation)
            for azimuth in range(0, 360, 45):
                heading = math.radians(azimuth)
                offset = (radius*math.cos(angle)*math.cos(heading),
                          radius*math.cos(angle)*math.sin(heading), radius*math.sin(angle))
                points.append(tuple(a+b for a, b in zip(target, offset)))
        points.append((target[0], target[1], target[2]+radius))
    elif mode != "fixed":
        raise ValueError("Unknown camera candidate mode")
    unique = dict.fromkeys(tuple(round(float(v), 7) for v in point) for point in points)
    return tuple(Viewpoint(f"view_{i+1}", optical_look_at(point, target, frame))
                 for i, point in enumerate(unique))
