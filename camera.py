"""
camera.py
---------
Thin wrapper around cv2.VideoCapture that provides a clean, safe interface for
reading frames from a webcam or any video device.

Usage
-----
    stream = CameraStream(index=0)
    ok, frame = stream.read_frame()
    stream.release()
"""

import cv2
import numpy as np

import config


class CameraStream:
    """
    Manages a single webcam / video-device capture session.

    Parameters
    ----------
    index : int
        OpenCV device index (default taken from config.CAMERA_INDEX).

    Raises
    ------
    RuntimeError
        If the camera cannot be opened at construction time.
    """

    def __init__(self, index: int = config.CAMERA_INDEX) -> None:
        self._cap = cv2.VideoCapture(index)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"[CameraStream] Cannot open camera at index {index}. "
                "Check that the device is connected and not in use."
            )

        print(f"[CameraStream] Opened camera index={index}  "
              f"FPS={self.get_fps():.1f}  "
              f"Resolution={int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    # ------------------------------------------------------------------
    def read_frame(self) -> tuple[bool, np.ndarray]:
        """
        Capture a single frame from the camera.

        Returns
        -------
        (success, frame) : (bool, ndarray)
            *success* is False if the camera failed to deliver a frame.
            *frame* is a BGR ndarray; may be empty/None when success is False.
        """
        success, frame = self._cap.read()
        return success, frame

    # ------------------------------------------------------------------
    def get_fps(self) -> float:
        """
        Return the camera's reported FPS, falling back to 30 if unknown.
        """
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 0 else 30.0

    # ------------------------------------------------------------------
    def release(self) -> None:
        """Release the underlying VideoCapture and any associated resources."""
        if self._cap.isOpened():
            self._cap.release()
            print("[CameraStream] Camera released.")
