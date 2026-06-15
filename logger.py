"""
logger.py
---------
CSV frame-level logging for the Patient Intent Engine.

Every processed frame can be written to intent_log.csv so that sessions can
be reviewed offline (e.g. for clinical audit or algorithm tuning).

Usage
-----
    log = IntentLogger()
    log.log(ts, "LEFT", "LEFT", "none", "NO", None)
    log.close()
"""

from __future__ import annotations

import csv
import os
from typing import Optional

import config

_LOG_FILENAME = "intent_log.csv"
_HEADERS = [
    "timestamp",
    "raw_gaze",
    "stable_gaze",
    "blink_event",
    "candidate_intent",
    "final_intent",
]


class IntentLogger:
    """
    Appends one row per processed frame to a CSV file.

    Logging is completely optional — if config.LOG_ENABLED is False the class
    initialises successfully but all log() calls are silent no-ops.
    """

    def __init__(self) -> None:
        self._file = None
        self._writer = None

        if not config.LOG_ENABLED:
            print("[IntentLogger] Logging disabled via config.LOG_ENABLED=False.")
            return

        try:
            # Open in write mode to start a fresh log each session.
            self._file = open(_LOG_FILENAME, "w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=_HEADERS)
            self._writer.writeheader()
            self._file.flush()
            print(f"[IntentLogger] Logging to '{os.path.abspath(_LOG_FILENAME)}'")
        except OSError as exc:
            print(f"[IntentLogger] WARNING — could not open log file: {exc}")
            self._file = None
            self._writer = None

    # ------------------------------------------------------------------
    def log(
        self,
        timestamp: float,
        raw_gaze: str,
        stable_gaze: Optional[str],
        blink_event: str,
        candidate_intent: Optional[str],
        final_intent: Optional[str],
    ) -> None:
        """
        Write one frame's data to the CSV file.

        All parameters that may be None are stored as the empty string.
        This method is a no-op when logging is disabled or unavailable.
        """
        if self._writer is None or self._file is None:
            return

        try:
            self._writer.writerow({
                "timestamp":       f"{timestamp:.4f}",
                "raw_gaze":        raw_gaze,
                "stable_gaze":     stable_gaze or "",
                "blink_event":     blink_event,
                "candidate_intent": candidate_intent or "",
                "final_intent":    final_intent or "",
            })
            # Flush every row so data is never lost on crash.
            self._file.flush()
        except Exception as exc:
            print(f"[IntentLogger] WARNING — log write failed: {exc}")

    # ------------------------------------------------------------------
    def close(self) -> None:
        """Flush and close the log file."""
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
                print("[IntentLogger] Log file closed.")
            except Exception as exc:
                print(f"[IntentLogger] WARNING — close failed: {exc}")
