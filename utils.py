"""
utils.py
--------
Shared utility functions used across multiple modules in the Patient Intent Engine.

All functions are pure (no side-effects) unless noted.
"""

from __future__ import annotations

import math
import time
from typing import Any


def euclidean_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """
    Return the Euclidean distance between two 2-D points.

    Parameters
    ----------
    p1, p2 : (x, y) numeric tuples.

    Returns
    -------
    float — Non-negative distance.
    """
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return math.sqrt(dx * dx + dy * dy)


def get_timestamp() -> float:
    """
    Return the current wall-clock time in seconds since the epoch.

    Using time.time() (not time.monotonic()) so that log timestamps are
    human-readable when converted.
    """
    return time.time()


def format_status(**kwargs: Any) -> str:
    """
    Build a single-line status string from keyword arguments.

    Each key-value pair is rendered as "KEY=value" separated by spaces.
    Values that are None are displayed as the string "None".

    Example
    -------
    >>> format_status(gaze="LEFT", blink="none", intent=None)
    'gaze=LEFT  blink=none  intent=None'
    """
    parts = []
    for key, value in kwargs.items():
        parts.append(f"{key}={value}")
    return "  ".join(parts)


def clamp(value: float, min_val: float, max_val: float) -> float:
    """
    Clamp *value* to the inclusive range [min_val, max_val].

    Parameters
    ----------
    value   : float — The value to clamp.
    min_val : float — Lower bound.
    max_val : float — Upper bound.

    Returns
    -------
    float — Clamped value.
    """
    return max(min_val, min(max_val, value))
