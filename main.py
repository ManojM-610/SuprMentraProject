"""
main.py — AI-Based Patient Intent Inference Engine
===================================================
Intent map:
    Look RIGHT + intentional blink  →  "Patient said YES"
    Look LEFT  + intentional blink  →  "Patient said NO"
    Look UP    + intentional blink  →  "Need Food"
    Look DOWN  + intentional blink  →  "Need Water"
    Double intentional blink        →  "EMERGENCY"   (instant override)

Press  q  or  Ctrl-C  to quit.
"""

from __future__ import annotations
import sys
import time
import cv2

import config
from camera       import CameraStream
from landmarks    import LandmarkExtractor
from blink_detector import BlinkDetector, compute_ear
from gaze_estimator import GazeEstimator
from stabilizer   import GazeStabilizer
from intent_engine import IntentEngine
from voice        import VoiceOutput
from logger       import IntentLogger
from utils        import get_timestamp

# ── HUD colours (BGR) ─────────────────────────────────────────────────────
_WHITE  = (255, 255, 255)
_CYAN   = (255, 220,   0)
_GREEN  = (  0, 220,  80)
_YELLOW = (  0, 200, 255)
_ORANGE = ( 30, 140, 255)
_RED    = (  0,  60, 255)
_DARK   = ( 20,  20,  20)

_FONT  = cv2.FONT_HERSHEY_SIMPLEX
_SCALE = 0.65
_THICK = 2


def _banner() -> None:
    print()
    print("=" * 62)
    print("  Patient Intent Inference Engine — LIVE")
    print("=" * 62)
    print("  RIGHT eye  + blink  =>  Patient said YES")
    print("  LEFT  eye  + blink  =>  Patient said NO")
    print("  UP    eye  + blink  =>  Need Food")
    print("  DOWN  eye  + blink  =>  Need Water")
    print("  Double blink (any)  =>  EMERGENCY")
    print("-" * 62)
    print(f"  EAR threshold    : {config.EAR_THRESHOLD}")
    print(f"  Intentional blink: >= {config.INTENTIONAL_BLINK_MIN_DURATION}s")
    print(f"  Double-blink gap : <= {config.DOUBLE_BLINK_MAX_INTERVAL}s")
    print(f"  Gaze dwell       : {config.GAZE_DWELL_DURATION}s")
    print(f"  Smoothing window : {config.SMOOTHING_WINDOW} frames")
    print("=" * 62)
    print("  Press Q to quit.")
    print()


def _hud(
    frame,
    raw: str,
    stable,
    blink: str,
    cand,
    intent,
    lear: float,
    rear: float,
    face_ok: bool,
) -> None:
    """Draw semi-transparent status overlay onto frame."""
    h, w = frame.shape[:2]

    # Dark bar background
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 175), _DARK, -1)
    cv2.addWeighted(bar, 0.55, frame, 0.45, 0, frame)

    def put(text, y, colour):
        cv2.putText(frame, text, (12, y), _FONT, _SCALE, colour, _THICK, cv2.LINE_AA)

    put(f"EAR  L:{lear:.3f}  R:{rear:.3f}", 28,  _WHITE)
    put(f"Gaze raw:{raw:<8} stable:{stable or '--'}", 58, _CYAN)
    put(f"Blink: {blink}", 88, _YELLOW)
    put(f"Candidate: {cand or '--'}", 118, _GREEN)

    if intent == "EMERGENCY":
        put("!! EMERGENCY !!", 148, _RED)
        cv2.rectangle(frame, (0,0), (w-1,h-1), _RED, 4)
    elif intent:
        put(f"CONFIRMED: {intent}", 148, _ORANGE)
        cv2.rectangle(frame, (0,0), (w-1,h-1), _ORANGE, 3)
    else:
        border = _GREEN if face_ok else _RED
        cv2.rectangle(frame, (0,0), (w-1,h-1), border, 2)

    # Candidate progress bar — shows how close to confirmation
    if cand:
        bar_w = int(w * 0.6)
        cv2.rectangle(frame, (10, h-25), (10+bar_w, h-10), (60,60,60), -1)
        fill = min(bar_w, bar_w)   # full bar while candidate is active
        cv2.rectangle(frame, (10, h-25), (10+fill, h-10), _GREEN, -1)
        cv2.putText(frame, f"BLINK TO CONFIRM: {cand}",
                    (12, h-12), _FONT, 0.5, _WHITE, 1, cv2.LINE_AA)


# ── Main loop ──────────────────────────────────────────────────────────────

def main() -> None:
    _banner()

    # ── Init ──────────────────────────────────────────────────────────
    try:
        cam = CameraStream(config.CAMERA_INDEX)
    except RuntimeError as e:
        print(f"[FATAL] {e}")
        sys.exit(1)

    extractor  = LandmarkExtractor()
    blink_det  = BlinkDetector()
    gaze_est   = GazeEstimator()
    stabilizer = GazeStabilizer()
    engine     = IntentEngine()
    tts        = VoiceOutput()
    log        = IntentLogger()

    face_present = False
    frame_n      = 0

    print("[READY] Camera open. Starting...\n")

    try:
        while True:
            ok, frame = cam.read_frame()
            if not ok or frame is None:
                continue                          # don't crash on bad frame

            frame = cv2.flip(frame, 1)            # mirror so left/right feel natural
            ts    = get_timestamp()
            frame_n += 1

            # ── Landmarks ─────────────────────────────────────────────
            data = extractor.extract(frame)

            if not data.get("detected"):
                if face_present:
                    blink_det.reset()
                    stabilizer.reset()
                    face_present = False

                # HUD on no-face frame
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0,0), (w-1,h-1), _RED, 3)
                cv2.putText(frame, "FACE NOT DETECTED", (12, 40),
                            _FONT, 0.9, _RED, 2, cv2.LINE_AA)
                log.log(ts, "NONE", None, "none", None, None)
                cv2.imshow("Patient Intent Engine", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            if not face_present:
                face_present = True

            # ── EAR + blink ───────────────────────────────────────────
            lear  = compute_ear(data["left_eye"])
            rear  = compute_ear(data["right_eye"])
            blink = blink_det.update(lear, rear, ts)

            # ── Gaze ─────────────────────────────────────────────────
            raw    = gaze_est.estimate(
                data["left_eye"], data["right_eye"],
                data["left_iris"], data["right_iris"],
            )
            stable = stabilizer.update(raw, ts)

            # ── Intent ────────────────────────────────────────────────
            intent = engine.update(stable, blink, ts)
            cand   = engine.get_candidate()

            # ── Speak + print confirmed intents ────────────────────
            if intent == "EMERGENCY":
                spoken = "Emergency! Please call for help immediately!"
                tts.speak(spoken)
                print("")
                print("!" * 55)
                print("  !! EMERGENCY !! — Double blink detected")
                print("  Speaking: " + spoken)
                print("!" * 55)
                print("")

            elif intent:
                # intent is the full confirmed phrase, e.g. "Patient said YES"
                tts.speak(intent)
                print("")
                print("*" * 55)
                print("  CONFIRMED: " + intent)
                print("  (Speaking through speaker now)")
                print("*" * 55)
                print("")

            # ── Console status every 8 frames (avoid terminal flood) ──
            if frame_n % 8 == 0:
                s_str = stable or "--"
                c_str = cand   or "--"
                print(f"  gaze={raw:<8} stable={s_str:<8} blink={blink:<14} cand={c_str}")

            # ── Log ───────────────────────────────────────────────────
            log.log(ts, raw, stable, blink, cand, intent)

            # ── HUD + display ─────────────────────────────────────────
            _hud(frame, raw, stable, blink, cand, intent, lear, rear, face_present)
            cv2.imshow("Patient Intent Engine", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[EXIT] q pressed.")
                break

    except KeyboardInterrupt:
        print("\n[EXIT] Ctrl-C.")

    finally:
        cam.release()
        extractor.close()
        tts.shutdown()
        log.close()
        cv2.destroyAllWindows()
        print("[DONE] Shutdown complete.")


if __name__ == "__main__":
    main()
