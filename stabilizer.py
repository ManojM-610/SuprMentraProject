"""
stabilizer.py — Rolling majority-vote gaze smoother with dwell gate.
"""

from __future__ import annotations
from collections import Counter, deque
from typing import Optional
import config

_DWELL_SLACK: float = 0.05   # 50 ms tolerance for float accumulation


class GazeStabilizer:
    """
    Emits a stable direction only after it has been the majority vote
    for at least GAZE_DWELL_DURATION seconds.
    """

    def __init__(self) -> None:
        self._win:      deque[str]        = deque(maxlen=config.SMOOTHING_WINDOW)
        self._majority: Optional[str]     = None
        self._start:    Optional[float]   = None

    def update(self, raw: str, ts: float) -> Optional[str]:
        self._win.append(raw)
        maj, _ = Counter(self._win).most_common(1)[0]

        if maj != self._majority:
            self._majority = maj
            self._start    = ts   # reset dwell clock

        if self._start is None:
            return None

        if (ts - self._start) >= (config.GAZE_DWELL_DURATION - _DWELL_SLACK):
            return maj
        return None

    def reset(self) -> None:
        self._win.clear()
        self._majority = None
        self._start    = None
