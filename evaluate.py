"""
evaluate.py — Live Accuracy Evaluation for Patient Intent Engine
================================================================
HOW IT WORKS:
  1. Opens your webcam.
  2. Shows a prompt on screen: "LOOK RIGHT NOW"
  3. Waits 3 seconds — records what the system PREDICTED during that window.
  4. Takes the majority prediction as the system's answer.
  5. Repeats for all 5 classes × TRIALS_PER_CLASS times.
  6. Computes: Accuracy, Precision, Recall, F1, Confusion Matrix.
  7. Saves confusion_matrix.png and results.csv to this folder.

HOW TO USE:
  python evaluate.py
  Follow the on-screen prompts. Keep your face visible.
"""

from __future__ import annotations
import sys
import time
import csv
import os
from collections import Counter

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")          # no display needed for saving PNG
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
)

import config
from camera         import CameraStream
from landmarks      import LandmarkExtractor
from blink_detector import BlinkDetector, compute_ear
from gaze_estimator import GazeEstimator
from stabilizer     import GazeStabilizer
from utils          import get_timestamp

# ── Evaluation settings ────────────────────────────────────────────────────
TRIALS_PER_CLASS  = 10       # how many times each direction is tested
COLLECT_SECONDS   = 3.0      # seconds to collect predictions per trial
COUNTDOWN_SECONDS = 2.0      # preparation time shown before each trial
DOUBLE_BLINK_REPS = 5        # separate double-blink trials

# Classes tested (gaze directions + double blink)
GAZE_CLASSES  = ["LEFT", "RIGHT", "UP", "DOWN"]
ALL_CLASSES   = ["LEFT", "RIGHT", "UP", "DOWN", "DOUBLE_BLINK"]

# Intent map (same as intent_engine.py)
INTENT_LABEL = {
    "LEFT":         "NO (LEFT)",
    "RIGHT":        "YES (RIGHT)",
    "UP":           "Need Food (UP)",
    "DOWN":         "Need Water (DOWN)",
    "DOUBLE_BLINK": "EMERGENCY",
}

# ── Colour palette (BGR) ───────────────────────────────────────────────────
C_WHITE  = (255, 255, 255)
C_GREEN  = (0, 220, 80)
C_YELLOW = (0, 200, 255)
C_RED    = (0, 60, 255)
C_CYAN   = (255, 220, 0)
C_DARK   = (20, 20, 20)
FONT     = cv2.FONT_HERSHEY_SIMPLEX


# ── Helpers ────────────────────────────────────────────────────────────────

def draw_bg(frame, alpha=0.60):
    h, w = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, h), C_DARK, -1)
    cv2.addWeighted(bar, alpha, frame, 1 - alpha, 0, frame)


def put(frame, text, y, colour=C_WHITE, scale=0.9, thick=2):
    cv2.putText(frame, text, (20, y), FONT, scale, colour, thick, cv2.LINE_AA)


def countdown(frame, label, seconds, cam, extractor, gaze_est, blink_det, stabilizer):
    """Show a countdown overlay while waiting for the subject to get ready."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        ok, frame = cam.read_frame()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        draw_bg(frame, 0.70)
        remaining = int(deadline - time.time()) + 1
        put(frame, f"GET READY: {label}", h // 2 - 60, C_YELLOW, 1.1, 3)
        put(frame, f"Starting in {remaining}...", h // 2 + 10, C_WHITE, 0.9)
        put(frame, "Keep face visible", h // 2 + 60, C_CYAN, 0.75)
        cv2.imshow("Evaluation", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return False
    return True


def collect_gaze_predictions(cam, extractor, gaze_est, blink_det, stabilizer,
                              seconds: float, expected: str) -> list[str]:
    """Collect raw gaze predictions for `seconds` seconds."""
    deadline = time.time() + seconds
    predictions = []
    blink_det.reset()
    stabilizer.reset()

    while time.time() < deadline:
        ok, frame = cam.read_frame()
        if not ok:
            continue
        frame  = cv2.flip(frame, 1)
        data   = extractor.extract(frame)
        ts     = get_timestamp()

        raw    = "CENTER"
        if data.get("detected"):
            raw = gaze_est.estimate(
                data["left_eye"], data["right_eye"],
                data["left_iris"], data["right_iris"],
            )
            lear = compute_ear(data["left_eye"])
            rear = compute_ear(data["right_eye"])
            blink_det.update(lear, rear, ts)
            predictions.append(raw)

        # Live overlay
        h, w = frame.shape[:2]
        remaining = max(0.0, deadline - time.time())
        draw_bg(frame, 0.55)
        put(frame, f"LOOK:  {expected}", 45, C_GREEN, 1.2, 3)
        put(frame, f"Detected: {raw}", 95, C_YELLOW, 0.9)
        put(frame, f"Time: {remaining:.1f}s", 135, C_WHITE, 0.85)
        samples = len(predictions)
        put(frame, f"Samples: {samples}", 170, C_CYAN, 0.75)
        # Border colour: green if matching, red if not
        border = C_GREEN if raw == expected else C_RED
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border, 3)
        cv2.imshow("Evaluation", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    return predictions


def collect_double_blink(cam, extractor, gaze_est, blink_det, stabilizer,
                          seconds: float) -> str:
    """Return 'DOUBLE_BLINK' if detected, else 'NONE'."""
    deadline = time.time() + seconds
    blink_det.reset()
    detected = False

    while time.time() < deadline:
        ok, frame = cam.read_frame()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        data  = extractor.extract(frame)
        ts    = get_timestamp()

        event = "none"
        if data.get("detected"):
            lear  = compute_ear(data["left_eye"])
            rear  = compute_ear(data["right_eye"])
            event = blink_det.update(lear, rear, ts)
            if event == "double_blink":
                detected = True

        h, w = frame.shape[:2]
        remaining = max(0.0, deadline - time.time())
        draw_bg(frame, 0.55)
        put(frame, "DO A DOUBLE BLINK NOW", 45, C_RED, 1.0, 3)
        put(frame, "(Blink slowly twice in a row)", 90, C_WHITE, 0.8)
        status_txt = "DOUBLE BLINK DETECTED!" if detected else f"Blink event: {event}"
        status_col = C_GREEN if detected else C_YELLOW
        put(frame, status_txt, 130, status_col, 0.85)
        put(frame, f"Time: {remaining:.1f}s", 165, C_WHITE, 0.75)
        border = C_GREEN if detected else C_RED
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border, 3)
        cv2.imshow("Evaluation", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    return "DOUBLE_BLINK" if detected else "NONE"


# ── Report generation ──────────────────────────────────────────────────────

def save_confusion_matrix(y_true, y_pred, labels, out_path="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, linecolor="gray",
        ax=ax, annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
    ax.set_ylabel("True Label",      fontsize=13, labelpad=10)
    ax.set_title("Confusion Matrix — Patient Intent Engine\n(Gaze Direction Classification)",
                 fontsize=14, fontweight="bold", pad=15)
    plt.xticks(rotation=30, ha="right", fontsize=11)
    plt.yticks(rotation=0,  fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {out_path}")


def save_per_class_bar(report_dict, labels, out_path="per_class_metrics.png"):
    metrics = ["precision", "recall", "f1-score"]
    x       = np.arange(len(labels))
    width   = 0.25
    colours = ["#4C72B0", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, metric in enumerate(metrics):
        vals = [report_dict.get(lbl, {}).get(metric, 0) for lbl in labels]
        bars = ax.bar(x + i * width, vals, width, label=metric.capitalize(),
                      color=colours[i], edgecolor="white", linewidth=0.8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=11, rotation=20, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Per-Class Precision / Recall / F1", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {out_path}")


def save_results_csv(y_true, y_pred, out_path="evaluation_results.csv"):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["trial", "true_label", "predicted_label", "correct"])
        for i, (t, p) in enumerate(zip(y_true, y_pred), 1):
            w.writerow([i, t, p, "YES" if t == p else "NO"])
    print(f"[Saved] {out_path}")


def print_report(y_true, y_pred, labels):
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=labels, zero_division=0, output_dict=False
    )
    report_dict = classification_report(
        y_true, y_pred, labels=labels, zero_division=0, output_dict=True
    )

    sep = "=" * 58
    print()
    print(sep)
    print("  EVALUATION RESULTS — Patient Intent Inference Engine")
    print(sep)
    print(f"  Total trials  : {len(y_true)}")
    print(f"  Correct       : {sum(t==p for t,p in zip(y_true,y_pred))}")
    print(f"  Overall Accuracy : {acc*100:.1f}%")
    print()
    print("  Per-class metrics:")
    print(report)
    print(sep)
    return report_dict


# ── Main evaluation loop ───────────────────────────────────────────────────

def main():
    print()
    print("=" * 58)
    print("  Patient Intent Engine — Live Accuracy Evaluation")
    print("=" * 58)
    print(f"  Gaze classes   : {GAZE_CLASSES}")
    print(f"  Trials / class : {TRIALS_PER_CLASS}")
    print(f"  Collect window : {COLLECT_SECONDS}s per trial")
    print(f"  Double-blink   : {DOUBLE_BLINK_REPS} trials")
    print()
    print("  Instructions:")
    print("  - Sit in front of webcam with good lighting.")
    print("  - When prompted, LOOK in the shown direction.")
    print("  - For DOUBLE BLINK: blink slowly TWICE in a row.")
    print("  - Press Q at any time to stop.")
    print()
    input("  Press ENTER to begin evaluation...")

    # Init components
    try:
        cam = CameraStream(config.CAMERA_INDEX)
    except RuntimeError as e:
        print(f"[FATAL] {e}")
        sys.exit(1)

    extractor  = LandmarkExtractor()
    gaze_est   = GazeEstimator()
    blink_det  = BlinkDetector()
    stabilizer = GazeStabilizer()

    y_true: list[str] = []
    y_pred: list[str] = []

    # ── Gaze trials ────────────────────────────────────────────────────
    for cls in GAZE_CLASSES:
        print(f"\n[Evaluating gaze: {cls}]  {TRIALS_PER_CLASS} trials")
        for trial in range(1, TRIALS_PER_CLASS + 1):
            print(f"  Trial {trial}/{TRIALS_PER_CLASS} ...", end="", flush=True)

            # Countdown
            ok2, frame = cam.read_frame()
            if not countdown(frame if ok2 else np.zeros((480,640,3), np.uint8),
                             cls, COUNTDOWN_SECONDS,
                             cam, extractor, gaze_est, blink_det, stabilizer):
                print("\n[QUIT] Evaluation aborted.")
                _finish(cam, extractor)
                return

            # Collect
            preds = collect_gaze_predictions(
                cam, extractor, gaze_est, blink_det, stabilizer,
                COLLECT_SECONDS, cls,
            )

            if not preds:
                predicted = "CENTER"   # no face detected
            else:
                predicted, _ = Counter(preds).most_common(1)[0]

            y_true.append(cls)
            y_pred.append(predicted)
            correct = "CORRECT" if predicted == cls else f"WRONG ({predicted})"
            print(f" -> {correct}")

    # ── Double-blink trials ────────────────────────────────────────────
    print(f"\n[Evaluating: DOUBLE_BLINK]  {DOUBLE_BLINK_REPS} trials")
    for trial in range(1, DOUBLE_BLINK_REPS + 1):
        print(f"  Trial {trial}/{DOUBLE_BLINK_REPS} ...", end="", flush=True)
        ok2, frame = cam.read_frame()
        if not countdown(frame if ok2 else np.zeros((480,640,3), np.uint8),
                         "DOUBLE BLINK", COUNTDOWN_SECONDS,
                         cam, extractor, gaze_est, blink_det, stabilizer):
            break
        predicted = collect_double_blink(
            cam, extractor, gaze_est, blink_det, stabilizer,
            COLLECT_SECONDS + 2.0,
        )
        y_true.append("DOUBLE_BLINK")
        y_pred.append(predicted)
        correct = "DETECTED" if predicted == "DOUBLE_BLINK" else "MISSED"
        print(f" -> {correct}")

    _finish(cam, extractor)

    if not y_true:
        print("No data collected.")
        return

    # ── Compute & display results ──────────────────────────────────────
    # Only include labels that actually appear
    all_labels = sorted(set(y_true) | set(y_pred))

    report_dict = print_report(y_true, y_pred, all_labels)
    save_results_csv(y_true, y_pred, "evaluation_results.csv")
    save_confusion_matrix(y_true, y_pred, all_labels, "confusion_matrix.png")
    save_per_class_bar(report_dict, all_labels, "per_class_metrics.png")

    # Show the confusion matrix image
    img = cv2.imread("confusion_matrix.png")
    if img is not None:
        cv2.imshow("Confusion Matrix", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    img2 = cv2.imread("per_class_metrics.png")
    if img2 is not None:
        cv2.imshow("Per-Class Metrics", img2)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print()
    print("Files saved in patient_intent_engine/:")
    print("  confusion_matrix.png")
    print("  per_class_metrics.png")
    print("  evaluation_results.csv")


def _finish(cam, extractor):
    cam.release()
    extractor.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
