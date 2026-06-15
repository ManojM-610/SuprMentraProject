"""
gaze_estimator.py — Iris-based gaze direction estimator.

After cv2.flip(frame,1) in main.py the frame is a mirror image:
  image-LEFT  = patient's physical RIGHT
  image-RIGHT = patient's physical LEFT
Labels are swapped to always reflect the patient's actual direction.
"""

from __future__ import annotations
import numpy as np

# ── Classification thresholds ─────────────────────────────────────────────
# Tune these if gaze detection feels sticky or oversensitive.
_H_RIGHT_THRESH = 0.40   # iris on image-left  (ratio < this) → patient RIGHT
_H_LEFT_THRESH  = 0.60   # iris on image-right (ratio > this) → patient LEFT
_V_UP_THRESH    = 0.36   # ratio < this → UP
_V_DOWN_THRESH  = 0.64   # ratio > this → DOWN


class GazeEstimator:
    """
    Stateless per-frame gaze classifier.
    Returns one of: LEFT  RIGHT  UP  DOWN  CENTER
    """

    @staticmethod
    def _center(pts: list[tuple[int,int]]) -> tuple[float,float]:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return float(sum(xs)/len(xs)), float(sum(ys)/len(ys))

    @staticmethod
    def _bbox(pts: list[tuple[int,int]]) -> tuple[float,float,float,float]:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0,x1 = float(min(xs)), float(max(xs))
        y0,y1 = float(min(ys)), float(max(ys))
        return x0, y0, x1-x0, y1-y0

    def _ratios(
        self,
        eye: list[tuple[int,int]],
        iris: list[tuple[int,int]],
    ) -> tuple[float,float] | None:
        if len(eye) < 6 or len(iris) < 4:
            return None
        cx, cy  = self._center(iris)
        ex,ey,ew,eh = self._bbox(eye)
        if ew < 1 or eh < 1:
            return None
        h = max(0.0, min(1.0, (cx - ex) / ew))
        v = max(0.0, min(1.0, (cy - ey) / eh))
        return h, v

    # ──────────────────────────────────────────────────────────────────
    def estimate(
        self,
        left_eye:   list[tuple[int,int]],
        right_eye:  list[tuple[int,int]],
        left_iris:  list[tuple[int,int]],
        right_iris: list[tuple[int,int]],
    ) -> str:
        """Returns gaze direction in patient-space (mirror-corrected)."""
        rl = self._ratios(left_eye,  left_iris)
        rr = self._ratios(right_eye, right_iris)
        valid = [r for r in (rl, rr) if r is not None]
        if not valid:
            return "CENTER"

        avg_h = sum(r[0] for r in valid) / len(valid)
        avg_v = sum(r[1] for r in valid) / len(valid)

        # ── Mirror correction: image-left = patient RIGHT ──────────────
        if avg_h < _H_RIGHT_THRESH:
            return "RIGHT"     # iris on image-left → patient looks RIGHT
        if avg_h > _H_LEFT_THRESH:
            return "LEFT"      # iris on image-right → patient looks LEFT
        if avg_v < _V_UP_THRESH:
            return "UP"
        if avg_v > _V_DOWN_THRESH:
            return "DOWN"
        return "CENTER"
