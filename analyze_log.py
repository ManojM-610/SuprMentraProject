"""
analyze_log.py — Generate Confusion Matrix & Metrics from intent_log.csv
=========================================================================
Reads intent_log.csv written by the Patient Intent Engine and produces:

  1. confusion_matrix_log.png      — raw_gaze vs stable_gaze agreement matrix
  2. gaze_distribution.png         — bar chart of all raw gaze directions
  3. blink_events.png              — pie chart of blink event types
  4. confirmed_intents.png         — bar chart of all confirmed intents
  5. metrics_report.txt            — full text report with accuracy/F1 etc.

How the confusion matrix works from logs:
  - raw_gaze   = what the system detected frame-by-frame (ground truth proxy)
  - stable_gaze = what passed the dwell/majority filter (system prediction)
  - Only rows where BOTH are non-empty are used (i.e., face detected + dwell met)
  - This shows how well the stabiliser agrees with the raw gaze signal.

Run:
  python analyze_log.py
  python analyze_log.py --log my_other_log.csv
"""

from __future__ import annotations
import csv
import sys
import os
import argparse
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
)

# ── Styling ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":  "DejaVu Sans",
    "font.size":    11,
    "figure.dpi":   120,
})

GAZE_ORDER   = ["LEFT", "RIGHT", "UP", "DOWN", "CENTER"]
INTENT_ORDER = ["Patient said NO", "Patient said YES",
                "Need Food", "Need Water", "EMERGENCY"]


# ── Load CSV ───────────────────────────────────────────────────────────────

def load_log(path: str) -> list[dict]:
    if not os.path.exists(path):
        print(f"[ERROR] Log file not found: {path}")
        sys.exit(1)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"[Log] Loaded {len(rows):,} rows from '{path}'")
    return rows


# ── 1. Confusion Matrix: raw_gaze vs stable_gaze ──────────────────────────

def confusion_raw_vs_stable(rows: list[dict]) -> None:
    """
    Treats raw_gaze as the 'true' label and stable_gaze as the 'predicted'
    label. Only rows where BOTH are non-empty are used.
    """
    y_true, y_pred = [], []
    for r in rows:
        raw    = r["raw_gaze"].strip()
        stable = r["stable_gaze"].strip()
        if raw and stable and raw != "NONE":
            y_true.append(raw)
            y_pred.append(stable)

    if not y_true:
        print("[WARN] No rows with both raw_gaze AND stable_gaze — skipping CM.")
        return

    labels = sorted(set(y_true) | set(y_pred))

    # Preserve logical order where possible
    ordered = [l for l in GAZE_ORDER if l in labels] + \
              [l for l in labels if l not in GAZE_ORDER]

    cm  = confusion_matrix(y_true, y_pred, labels=ordered)
    acc = accuracy_score(y_true, y_pred)
    report_dict = classification_report(
        y_true, y_pred, labels=ordered, zero_division=0, output_dict=True
    )
    report_txt = classification_report(
        y_true, y_pred, labels=ordered, zero_division=0
    )

    # ── Plot ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 7))
    mask = cm == 0   # don't annotate zeros
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=ordered, yticklabels=ordered,
        linewidths=0.6, linecolor="#cccccc",
        ax=ax, annot_kws={"size": 13, "weight": "bold"},
        mask=False,
    )
    # Highlight diagonal (correct predictions) with a green tint overlay
    for i in range(len(ordered)):
        ax.add_patch(plt.Rectangle(
            (i, i), 1, 1,
            fill=True, color="#2ecc71", alpha=0.15, zorder=2,
        ))

    ax.set_xlabel("Predicted (Stable Gaze)", fontsize=13, labelpad=10)
    ax.set_ylabel("True (Raw Gaze)",          fontsize=13, labelpad=10)
    ax.set_title(
        f"Confusion Matrix — Gaze Stabilisation\n"
        f"raw_gaze (true) vs stable_gaze (predicted) | "
        f"Accuracy = {acc*100:.1f}%  |  n={len(y_true):,} frames",
        fontsize=12, fontweight="bold", pad=14,
    )
    plt.xticks(rotation=30, ha="right", fontsize=11)
    plt.yticks(rotation=0,  fontsize=11)
    plt.tight_layout()
    plt.savefig("confusion_matrix_log.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[Saved] confusion_matrix_log.png")

    # ── Text report ───────────────────────────────────────────────────
    with open("metrics_report.txt", "w", encoding="utf-8") as f:
        f.write("=" * 62 + "\n")
        f.write("  PATIENT INTENT ENGINE — ACCURACY REPORT (from log)\n")
        f.write("=" * 62 + "\n\n")
        f.write(f"  Log rows analysed    : {len(rows):,}\n")
        f.write(f"  Frames with gaze     : {len(y_true):,}\n")
        f.write(f"  Overall Accuracy     : {acc*100:.2f}%\n\n")
        macro = report_dict.get("macro avg", {})
        f.write(f"  Macro Precision : {macro.get('precision',0)*100:.2f}%\n")
        f.write(f"  Macro Recall    : {macro.get('recall',0)*100:.2f}%\n")
        f.write(f"  Macro F1-Score  : {macro.get('f1-score',0)*100:.2f}%\n\n")
        f.write("  Per-class metrics (raw_gaze → stable_gaze):\n\n")
        f.write(report_txt)
        f.write("\n" + "=" * 62 + "\n")

    print("[Saved] metrics_report.txt")

    # Console summary
    print()
    print("=" * 62)
    print("  GAZE STABILISATION ACCURACY REPORT")
    print("=" * 62)
    print(f"  Total frames analysed : {len(y_true):,}")
    print(f"  Overall Accuracy      : {acc*100:.2f}%")
    print(f"  Macro F1-Score        : {macro.get('f1-score',0)*100:.2f}%")
    print()
    print(report_txt)
    print("=" * 62)

    return report_dict, ordered


# ── 2. Raw gaze distribution ───────────────────────────────────────────────

def plot_gaze_distribution(rows: list[dict]) -> None:
    counts = Counter(
        r["raw_gaze"].strip()
        for r in rows
        if r["raw_gaze"].strip() and r["raw_gaze"].strip() != "NONE"
    )
    if not counts:
        return

    labels = [l for l in GAZE_ORDER if l in counts] + \
             [l for l in counts if l not in GAZE_ORDER]
    values = [counts[l] for l in labels]
    total  = sum(values)
    pcts   = [v / total * 100 for v in values]

    colours = ["#3498db","#2ecc71","#e67e22","#e74c3c","#9b59b6","#1abc9c"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=colours[:len(labels)],
                  edgecolor="white", linewidth=1.2)
    for bar, v, p in zip(bars, values, pcts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{v:,}\n({p:.1f}%)", ha="center", va="bottom", fontsize=10)

    ax.set_xlabel("Gaze Direction", fontsize=12)
    ax.set_ylabel("Frame Count",    fontsize=12)
    ax.set_title(f"Raw Gaze Distribution  (n={total:,} frames)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("gaze_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[Saved] gaze_distribution.png")


# ── 3. Blink events ────────────────────────────────────────────────────────

def plot_blink_events(rows: list[dict]) -> None:
    counts = Counter(r["blink_event"].strip() for r in rows if r["blink_event"].strip())
    if not counts:
        return

    labels = list(counts.keys())
    values = list(counts.values())
    colours = ["#95a5a6","#3498db","#e74c3c","#f39c12"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie
    wedges, texts, autotexts = ax1.pie(
        values, labels=labels, colors=colours[:len(labels)],
        autopct="%1.1f%%", startangle=140,
        textprops={"fontsize": 11},
    )
    for at in autotexts:
        at.set_fontweight("bold")
    ax1.set_title("Blink Event Distribution", fontsize=13, fontweight="bold")

    # Bar
    bars = ax2.bar(labels, values, color=colours[:len(labels)],
                   edgecolor="white", linewidth=1.2)
    for bar, v in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 str(v), ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Blink Event", fontsize=12)
    ax2.set_ylabel("Count",       fontsize=12)
    ax2.set_title("Blink Event Counts", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Blink Detection Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("blink_events.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[Saved] blink_events.png")


# ── 4. Confirmed intents ───────────────────────────────────────────────────

def plot_confirmed_intents(rows: list[dict]) -> None:
    counts = Counter(
        r["final_intent"].strip()
        for r in rows
        if r["final_intent"].strip()
    )
    if not counts:
        print("[INFO] No confirmed intents found in log.")
        return

    labels = list(counts.keys())
    values = list(counts.values())
    colours = ["#2ecc71","#3498db","#e67e22","#9b59b6","#e74c3c"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(labels, values, color=colours[:len(labels)],
                   edgecolor="white", linewidth=1)
    for bar, v in zip(bars, values):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                str(v), va="center", fontsize=12, fontweight="bold")
    ax.set_xlabel("Confirmation Count", fontsize=12)
    ax.set_title(f"Confirmed Intents from Log  (total={sum(values)})",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_xlim(0, max(values) * 1.2)
    plt.tight_layout()
    plt.savefig("confirmed_intents.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[Saved] confirmed_intents.png")


# ── 5. Per-class metrics bar chart ─────────────────────────────────────────

def plot_per_class_metrics(report_dict: dict, labels: list[str]) -> None:
    metrics  = ["precision", "recall", "f1-score"]
    x        = np.arange(len(labels))
    width    = 0.25
    colours  = ["#4C72B0", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, metric in enumerate(metrics):
        vals = [report_dict.get(lbl, {}).get(metric, 0) for lbl in labels]
        bars = ax.bar(x + i * width, vals, width, label=metric.capitalize(),
                      color=colours[i], edgecolor="white", linewidth=0.8)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.01,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=11, rotation=20, ha="right")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score (0–1)", fontsize=12)
    ax.set_title("Per-Class Precision / Recall / F1-Score\n(Gaze Stabilisation from Log)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("per_class_metrics_log.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[Saved] per_class_metrics_log.png")


# ── Entry point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Analyze intent_log.csv")
    parser.add_argument("--log", default="intent_log.csv",
                        help="Path to CSV log file (default: intent_log.csv)")
    args = parser.parse_args()

    rows = load_log(args.log)
    print(f"[Info] Generating reports from {len(rows):,} log frames...")
    print()

    result = confusion_raw_vs_stable(rows)
    plot_gaze_distribution(rows)
    plot_blink_events(rows)
    plot_confirmed_intents(rows)

    if result:
        report_dict, ordered = result
        plot_per_class_metrics(report_dict, ordered)

    print()
    print("=" * 55)
    print("  All outputs saved in patient_intent_engine/ :")
    print("    confusion_matrix_log.png")
    print("    per_class_metrics_log.png")
    print("    gaze_distribution.png")
    print("    blink_events.png")
    print("    confirmed_intents.png")
    print("    metrics_report.txt")
    print("=" * 55)


if __name__ == "__main__":
    main()
