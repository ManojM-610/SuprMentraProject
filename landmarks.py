"""
landmarks.py
------------
Extracts facial landmark coordinates from a BGR frame using MediaPipe FaceMesh.

The output dictionary provides pixel-space (x, y) tuples for both eye contours
and both iris centres, plus an approximate face bounding box.

Usage
-----
    extractor = LandmarkExtractor()
    data = extractor.extract(frame)
    if data["detected"]:
        left_eye_pts = data["left_eye"]   # list of (x, y)
"""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

import config

# ---------------------------------------------------------------------------
# MediaPipe FaceMesh landmark index groups
# Standard 468-point mesh + iris refinement (indices 468-477)
# ---------------------------------------------------------------------------

_LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
_RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
_LEFT_IRIS_IDX  = [468, 469, 470, 471, 472]
_RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]


class LandmarkExtractor:
    """
    Wraps MediaPipe FaceMesh to extract eye and iris landmarks.

    The FaceMesh model runs in streaming (non-static) mode for performance and
    is limited to a single face per frame.  Iris refinement is enabled so that
    the 10 additional iris landmarks (indices 468-477) are available.

    Parameters
    ----------
    None — configuration is taken from config.py.
    """

    def __init__(self) -> None:
        mp_face_mesh = mp.solutions.face_mesh  # type: ignore[attr-defined]

        self._mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,          # enables iris landmarks 468-477
            min_detection_confidence=config.FACE_CONFIDENCE_THRESHOLD,
            min_tracking_confidence=0.5,
        )

        print("[LandmarkExtractor] MediaPipe FaceMesh initialised.")

    # ------------------------------------------------------------------
    def extract(self, frame: np.ndarray) -> dict:
        """
        Run FaceMesh on *frame* and return a dictionary of landmark data.

        Parameters
        ----------
        frame : ndarray
            BGR image from cv2.VideoCapture.

        Returns
        -------
        dict with keys:
            "detected"   : bool
            "left_eye"   : list of (x, y) pixel tuples  (6 points)
            "right_eye"  : list of (x, y) pixel tuples  (6 points)
            "left_iris"  : list of (x, y) pixel tuples  (5 points)
            "right_iris" : list of (x, y) pixel tuples  (5 points)
            "face_box"   : (x, y, w, h) bounding box in pixels

        If no face is detected the dict contains only {"detected": False}.
        """
        # MediaPipe works on RGB; convert in place (no copy needed here).
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mesh.process(rgb)

        if not results.multi_face_landmarks:
            return {"detected": False}

        # We requested max_num_faces=1, so take the first (only) result.
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]

        def _px(idx: int) -> tuple[int, int]:
            """Convert normalised landmark to integer pixel coordinates."""
            lm = face_landmarks.landmark[idx]
            return (int(lm.x * w), int(lm.y * h))

        left_eye  = [_px(i) for i in _LEFT_EYE_IDX]
        right_eye = [_px(i) for i in _RIGHT_EYE_IDX]

        # Iris landmarks are only present when refine_landmarks=True.
        try:
            left_iris  = [_px(i) for i in _LEFT_IRIS_IDX]
            right_iris = [_px(i) for i in _RIGHT_IRIS_IDX]
        except (IndexError, AttributeError):
            # Older MediaPipe builds without iris refinement.
            left_iris  = []
            right_iris = []

        # Build an approximate face bounding box from all visible landmarks.
        all_x = [face_landmarks.landmark[i].x * w for i in range(468)]
        all_y = [face_landmarks.landmark[i].y * h for i in range(468)]
        x_min, x_max = int(min(all_x)), int(max(all_x))
        y_min, y_max = int(min(all_y)), int(max(all_y))
        face_box = (x_min, y_min, x_max - x_min, y_max - y_min)

        return {
            "detected":   True,
            "left_eye":   left_eye,
            "right_eye":  right_eye,
            "left_iris":  left_iris,
            "right_iris": right_iris,
            "face_box":   face_box,
        }

    # ------------------------------------------------------------------
    def close(self) -> None:
        """Release MediaPipe resources."""
        self._mesh.close()
