"""
config.py — Patient Intent Inference Engine
All tunable constants. Change values here only.
"""

# ── Blink detection ────────────────────────────────────────────────────────
EAR_THRESHOLD: float               = 0.23   # eye CLOSED below this (raise if blinks not detected)
NATURAL_BLINK_MAX_DURATION: float  = 0.10   # < this  -> natural (ignored)
INTENTIONAL_BLINK_MIN_DURATION: float = 0.18  # >= this -> intentional blink (lower = easier to trigger)
DOUBLE_BLINK_MAX_INTERVAL: float   = 1.20   # max gap (seconds) between TWO blinks to count as double-blink

# ── Gaze stabilisation ────────────────────────────────────────────────────
GAZE_DWELL_DURATION: float  = 0.8    # seconds of stable gaze to load a candidate
SMOOTHING_WINDOW: int       = 6      # majority-vote window size (fewer = more responsive)

# ── Intent engine ─────────────────────────────────────────────────────────
CANDIDATE_TIMEOUT: float = 6.0   # seconds before loaded candidate auto-expires
SPEECH_COOLDOWN: float   = 4.0   # seconds before same phrase can be spoken again

# ── Face detection ────────────────────────────────────────────────────────
FACE_CONFIDENCE_THRESHOLD: float = 0.5

# ── System toggles ────────────────────────────────────────────────────────
SPEECH_ENABLED: bool = True
LOG_ENABLED: bool    = True
CAMERA_INDEX: int    = 0
