"""
blink_detector.py — EAR-based blink classifier.

Events:
    "none"         — eye open, nothing happening
    "natural"      — short involuntary blink (< NATURAL_BLINK_MAX_DURATION)
    "intentional"  — deliberate slow blink   (>= INTENTIONAL_BLINK_MIN_DURATION)
    "double_blink" — two intentional blinks within DOUBLE_BLINK_MAX_INTERVAL
"""

from __future__ import annotations
import math
from typing import Optional
import config


def compute_ear(pts: list[tuple[int,int]]) -> float:
    """
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    Returns 1.0 (open) if data is insufficient or eye is zero-width.
    """
    if len(pts) < 6:
        return 1.0
    p1,p2,p3,p4,p5,p6 = pts[:6]

    def d(a,b):
        return math.hypot(a[0]-b[0], a[1]-b[1])

    horiz = d(p1,p4)
    if horiz < 1e-6:
        return 1.0
    return (d(p2,p6) + d(p3,p5)) / (2.0 * horiz)


class BlinkDetector:
    """
    Stateful: tracks closure start time and last intentional-blink end time.
    """

    def __init__(self) -> None:
        self._closed:    bool           = False
        self._start:     Optional[float] = None
        self._last_end:  Optional[float] = None   # end of last intentional blink

    def update(self, left_ear: float, right_ear: float, ts: float) -> str:
        avg = (left_ear + right_ear) / 2.0

        # ── Eye closing ────────────────────────────────────────────────
        if avg < config.EAR_THRESHOLD:
            if not self._closed:
                self._closed = True
                self._start  = ts
            return "none"

        # ── Eye just opened ────────────────────────────────────────────
        if self._closed:
            self._closed = False
            if self._start is None:
                return "none"

            duration = ts - self._start
            self._start = None

            if duration < config.NATURAL_BLINK_MAX_DURATION:
                return "natural"          # too short — involuntary

            if duration < config.INTENTIONAL_BLINK_MIN_DURATION:
                return "none"             # ambiguous zone — ignore

            # Intentional blink confirmed ──────────────────────────────
            if (
                self._last_end is not None
                and (ts - self._last_end) <= config.DOUBLE_BLINK_MAX_INTERVAL
            ):
                self._last_end = None     # reset for next chain
                return "double_blink"

            self._last_end = ts
            return "intentional"

        return "none"

    def reset(self) -> None:
        self._closed  = False
        self._start   = None
        self._last_end = None
