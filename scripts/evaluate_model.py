"""
Evaluate the saved model on the test set.

Generates:
  1. Confusion matrix heatmap   → models/confusion_matrix.png
  2. Per-sign precision report  → models/per_sign_report.json
     (flags classes below 90% precision and lists top confusable pairs)

Usage:
    python scripts/evaluate_model.py
    python scripts/evaluate_model.py --threshold 0.85   # custom precision threshold
    python scripts/evaluate_model.py --no-plot          # skip matplotlib (headless)
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    LABEL_ENCODER_PATH,
    LANDMARKS_DIR,
    MODELS_DIR,
    RF_MODEL_PATH,
    SCALER_PATH,
)


def _print_banner(title: str) -> None:
    width = 66
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")


def evaluate(
    threshold: float = 0.90,
    plot: bool = True,
) -> dict:
    """
    Full evaluation pipeline.

    Args:
        threshold: Precision threshold below which a class is flagged.
        plot:      Whether to generate the confusion matrix PNG.

    Returns:
        A dict with 'overall', 'per_class', 'confusable_pairs', 'below_threshold'.
    """
    # ── Load artifacts ────────────────────────────────────────────────────────
    print("Loading model artifacts…")
    model  = joblib.load(RF_MODEL_PATH)
    le     = joblib.load(LABEL_ENCODER_PATH)
    scaler = joblib.load(SCALER_PATH)

    # ── Load test set ─────────────────────────────────────────────────────────
    test_path = LANDMARKS_DIR / "landmarks_test.csv"
    df = pd.read_csv(test_path)
    feature_cols = [c for c in df.columns if c.startswith("f")]
    X_test = scaler.transform(df[feature_cols].values.astype(np.float32))
    y_true = le.transform(df["label"].values)
    class_names = list(le.classes_)

    # ── Predict ───────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_true, y_pred)

    # ── Overall report ────────────────────────────────────────────────────────
    _print_banner("Overall Test Set Results")
    print(f"  Accuracy : {acc*100:.2f}%  ({int(acc * len(y_true))} / {len(y_true)} correct)")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # ── Per-class metrics ──────────────────────────────────────────────────────
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names))
    )

    per_class = {}
    for i, cls in enumerate(class_names):
        per_class[cls] = {
            "precision": round(float(precision[i]), 4),
            "recall":    round(float(recall[i]),    4),
            "f1":        round(float(f1[i]),         4),
            "support":   int(support[i]),
        }

    # ── Confusable pairs ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    confusable_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confusable_pairs.append({
                    "true":      class_names[i],
                    "predicted": class_names[j],
                    "errors":    int(cm[i, j]),
                    "error_pct": round(cm[i, j] / max(1, support[i]) * 100, 1),
                })
    confusable_pairs.sort(key=lambda x: x["errors"], reverse=True)

    # ── Below-threshold classes ───────────────────────────────────────────────
    below_threshold = [
        cls for cls, m in per_class.items()
        if m["precision"] < threshold
    ]

    _print_banner(f"Per-Sign Precision Analysis (threshold = {threshold*100:.0f}%)")

    if below_threshold:
        print(f"  ⚠ {len(below_threshold)} sign(s) below {threshold*100:.0f}% precision:")
        for cls in sorted(below_threshold):
            m = per_class[cls]
            print(f"    {cls:>12}  prec={m['precision']*100:.1f}%  rec={m['recall']*100:.1f}%  f1={m['f1']*100:.1f}%  n={m['support']}")
    else:
        print(f"  ✓ All {len(class_names)} signs meet the {threshold*100:.0f}% precision threshold.")

    if confusable_pairs:
        _print_banner("Top Confusable Pairs")
        print(f"  {'True Label':>14}  {'Predicted':>14}  {'Errors':>7}  {'Error %':>8}")
        print("  " + "─" * 50)
        for pair in confusable_pairs[:15]:
            print(
                f"  {pair['true']:>14}  {pair['predicted']:>14}  "
                f"{pair['errors']:>7}  {pair['error_pct']:>7.1f}%"
            )
        if len(confusable_pairs) > 15:
            print(f"  … and {len(confusable_pairs) - 15} more pairs")

    # ── Signs sorted by precision (worst first) ───────────────────────────────
    _print_banner("Signs Ranked by Precision (worst → best)")
    sorted_classes = sorted(per_class.items(), key=lambda kv: kv[1]["precision"])
    for cls, m in sorted_classes:
        bar_len = int(m["precision"] * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        flag = " ⚠" if m["precision"] < threshold else ""
        print(f"  {cls:>12}  [{bar}]  {m['precision']*100:.1f}%{flag}")

    # ── Confusion matrix plot ──────────────────────────────────────────────────
    if plot:
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig, ax = plt.subplots(figsize=(22, 20))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                xticklabels=class_names,
                yticklabels=class_names,
                cmap="Blues",
                ax=ax,
                linewidths=0.3,
            )
            ax.set_xlabel("Predicted", fontsize=12)
            ax.set_ylabel("True", fontsize=12)
            ax.set_title(
                f"Confusion Matrix — Test Accuracy: {acc*100:.1f}%\n"
                f"({len(class_names)} ASL signs, {len(y_true)} test samples)",
                fontsize=14,
            )
            plt.tight_layout()
            out_path = MODELS_DIR / "confusion_matrix.png"
            plt.savefig(out_path, dpi=150)
            plt.close()
            print(f"\nConfusion matrix saved → {out_path}")
        except ImportError:
            print("\n(Matplotlib/Seaborn not installed; skipping confusion matrix plot)")

    # ── Save JSON report ──────────────────────────────────────────────────────
    report = {
        "overall": {
            "accuracy": round(float(acc), 4),
            "n_test_samples": len(y_true),
            "n_classes": len(class_names),
        },
        "per_class": per_class,
        "confusable_pairs": confusable_pairs,
        "below_threshold": below_threshold,
        "precision_threshold": threshold,
    }
    report_path = MODELS_DIR / "per_sign_report.json"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"Per-sign report saved → {report_path}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained ASL classifier")
    parser.add_argument(
        "--threshold", type=float, default=0.90,
        help="Precision threshold for flagging low-accuracy classes (default: 0.90)"
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Skip confusion matrix plot (useful in headless/CI environments)"
    )
    args = parser.parse_args()
    evaluate(threshold=args.threshold, plot=not args.no_plot)
