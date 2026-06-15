"""
intent_engine.py — Two-phase gaze + blink intent state machine.

INTENT MAP (corrected per patient requirements):
    LEFT  → Patient said NO
    RIGHT → Patient said YES
    UP    → Need Food
    DOWN  → Need Water
    Double intentional blink → EMERGENCY  (bypasses all state)
"""

from __future__ import annotations
from typing import Optional
import config


class IntentEngine:
    """
    Phase 1: Sustained gaze loads a candidate.
    Phase 2: Intentional blink confirms it and speaks it.
    Double-blink is an instant EMERGENCY override.
    """

    # ── Gaze direction → spoken phrase ────────────────────────────────────
    INTENT_MAP: dict[str, str] = {
        "LEFT":  "Patient said NO",
        "RIGHT": "Patient said YES",
        "UP":    "Need Food",
        "DOWN":  "Need Water",
    }

    def __init__(self) -> None:
        self._candidate: Optional[str]        = None
        self._candidate_set_time: Optional[float] = None
        self._last_confirmed: Optional[str]   = None
        self._last_confirmed_time: Optional[float] = None

    # ──────────────────────────────────────────────────────────────────────
    def update(
        self,
        stable_gaze: Optional[str],
        blink_event: str,
        timestamp: float,
    ) -> Optional[str]:
        """
        Returns confirmed intent string, or None.
        'EMERGENCY' is returned immediately on double_blink.
        """

        # 1. Double-blink → instant EMERGENCY, clears all state.
        if blink_event == "double_blink":
            self._reset_candidate()
            return "EMERGENCY"

        # 2. Expire stale candidate.
        if (
            self._candidate is not None
            and self._candidate_set_time is not None
            and (timestamp - self._candidate_set_time) > config.CANDIDATE_TIMEOUT
        ):
            self._reset_candidate()

        # 3. Load candidate from stable gaze (not CENTER).
        if stable_gaze is not None and stable_gaze in self.INTENT_MAP:
            phrase = self.INTENT_MAP[stable_gaze]
            if phrase != self._candidate:
                self._candidate = phrase
                self._candidate_set_time = timestamp

        # 4. CENTER gaze does NOT clear candidate (patient may look forward
        #    between gazing at direction and blinking to confirm).

        # 5. Intentional blink → confirm loaded candidate.
        if blink_event == "intentional" and self._candidate is not None:
            confirmed = self._candidate
            self._reset_candidate()

            # Cooldown: suppress if same phrase was just confirmed.
            if (
                confirmed == self._last_confirmed
                and self._last_confirmed_time is not None
                and (timestamp - self._last_confirmed_time) < config.SPEECH_COOLDOWN
            ):
                return None   # cooldown active

            self._last_confirmed      = confirmed
            self._last_confirmed_time = timestamp
            return confirmed

        return None

    def get_candidate(self) -> Optional[str]:
        """Return the currently loaded (unconfirmed) candidate phrase."""
        return self._candidate

    def _reset_candidate(self) -> None:
        self._candidate          = None
        self._candidate_set_time = None
