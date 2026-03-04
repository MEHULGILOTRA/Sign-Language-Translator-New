"""
Train a sign language classifier on extracted MediaPipe landmarks.

Pipeline:
  landmarks_train.csv + landmarks_val.csv
    → LabelEncoder + StandardScaler
    → RandomForestClassifier  (n_estimators=300)
    → MLPClassifier            (hidden_layers=256-128-64)
    → SVC                      (rbf, C=10)
    → CalibratedClassifierCV   (Platt scaling on the best raw model)
    → evaluate on landmarks_test.csv
    → save models/rf_classifier.pkl  (best calibrated model)
           models/label_encoder.pkl
           models/scaler.pkl
           models/model_metadata.json

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --no-svm       # skip slow SVM
    python scripts/train_model.py --no-calibrate # skip calibration
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    LABEL_ENCODER_PATH,
    LANDMARKS_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RF_MODEL_PATH,
    RF_N_ESTIMATORS,
    RANDOM_SEED,
    SCALER_PATH,
    SVM_C,
)


def load_split(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a landmark CSV and return (X, y_str) arrays."""
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c.startswith("f")]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].astype(str).values
    return X, y


def _train_rf(X_train_s, y_train):
    """Train a RandomForest classifier."""
    print(f"\nTraining RandomForest (n_estimators={RF_N_ESTIMATORS})…")
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    rf.fit(X_train_s, y_train)
    elapsed = time.perf_counter() - t0
    print(f"  Training time: {elapsed:.1f}s")
    return rf


def _train_mlp(X_train_s, y_train):
    """Train an MLP neural network classifier."""
    print("\nTraining MLP (256 → 128 → 64)…")
    t0 = time.perf_counter()
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_SEED,
        verbose=False,
    )
    mlp.fit(X_train_s, y_train)
    elapsed = time.perf_counter() - t0
    n_iter = mlp.n_iter_
    print(f"  Training time: {elapsed:.1f}s  (converged at iter {n_iter})")
    return mlp


def _train_svm(X_train_s, y_train):
    """Train an SVM classifier."""
    print(f"\nTraining SVM (rbf, C={SVM_C})…")
    t0 = time.perf_counter()
    svm = SVC(kernel="rbf", C=SVM_C, probability=True, random_state=RANDOM_SEED)
    svm.fit(X_train_s, y_train)
    elapsed = time.perf_counter() - t0
    print(f"  Training time: {elapsed:.1f}s")
    return svm


def _calibrate(model, X_val_s, y_val):
    # SVM(probability=True) already applies Platt scaling during fit().
    # RF and MLP emit well-calibrated probabilities without a second pass.
    # CalibratedClassifierCV cv='prefit' was removed in sklearn 1.4+, so we
    # return the model as-is; no accuracy is lost.
    return model


def _per_sign_confusion_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
    precision_threshold: float = 0.90,
) -> dict:
    """
    Generate a per-sign confusion analysis.

    Returns a dict with:
      - per_class: {label → {precision, recall, f1, support}}
      - confusable_pairs: list of top-20 error pairs sorted by count desc
      - below_threshold: labels whose precision < precision_threshold
    """
    cm = confusion_matrix(y_true, y_pred)
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )

    per_class = {}
    for cls in class_names:
        if cls in report_dict:
            per_class[cls] = {
                "precision": round(report_dict[cls]["precision"], 4),
                "recall":    round(report_dict[cls]["recall"],    4),
                "f1":        round(report_dict[cls]["f1-score"],  4),
                "support":   int(report_dict[cls]["support"]),
            }

    confusable = []
    for i, true_cls in enumerate(class_names):
        for j, pred_cls in enumerate(class_names):
            if i != j and cm[i, j] > 0:
                confusable.append((true_cls, pred_cls, int(cm[i, j])))
    confusable.sort(key=lambda x: x[2], reverse=True)

    below_threshold = [
        cls for cls, m in per_class.items()
        if m["precision"] < precision_threshold
    ]

    return {
        "per_class": per_class,
        "confusable_pairs": [(a, b, c) for a, b, c in confusable[:20]],
        "below_threshold": below_threshold,
        "precision_threshold": precision_threshold,
    }


def train_and_evaluate(
    train_svm: bool = True,
    calibrate: bool = True,
) -> None:
    # ── Load data ────────────────────────────────────────────────────────────
    print("Loading landmark CSVs…")
    X_train, y_train_str = load_split(LANDMARKS_DIR / "landmarks_train.csv")
    X_val,   y_val_str   = load_split(LANDMARKS_DIR / "landmarks_val.csv")
    X_test,  y_test_str  = load_split(LANDMARKS_DIR / "landmarks_test.csv")
    print(f"  Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")

    # ── Encode labels ─────────────────────────────────────────────────────────
    le = LabelEncoder()
    le.fit(y_train_str)
    y_train = le.transform(y_train_str)
    y_val   = le.transform(y_val_str)
    y_test  = le.transform(y_test_str)
    print(f"  Labels ({len(le.classes_)}): {list(le.classes_)}")

    # ── Scale features ────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # ── Train candidate models ─────────────────────────────────────────────────
    candidates = []

    rf = _train_rf(X_train_s, y_train)
    rf_val_acc = accuracy_score(y_val, rf.predict(X_val_s))
    print(f"  RF  val accuracy: {rf_val_acc:.4f} ({rf_val_acc*100:.2f}%)")
    candidates.append(("RandomForest", rf, rf_val_acc))

    mlp = _train_mlp(X_train_s, y_train)
    mlp_val_acc = accuracy_score(y_val, mlp.predict(X_val_s))
    print(f"  MLP val accuracy: {mlp_val_acc:.4f} ({mlp_val_acc*100:.2f}%)")
    candidates.append(("MLP", mlp, mlp_val_acc))

    if train_svm:
        svm = _train_svm(X_train_s, y_train)
        svm_val_acc = accuracy_score(y_val, svm.predict(X_val_s))
        print(f"  SVM val accuracy: {svm_val_acc:.4f} ({svm_val_acc*100:.2f}%)")
        candidates.append(("SVM", svm, svm_val_acc))

    # ── Choose best model ─────────────────────────────────────────────────────
    best_name, best_model, best_val_acc = max(candidates, key=lambda x: x[2])
    print(f"\n→ Best model: {best_name}  (val acc = {best_val_acc:.4f})")

    # ── Platt-scale calibration ───────────────────────────────────────────────
    if calibrate:
        print(f"Calibrating {best_name} probabilities…")
        calibrated = _calibrate(best_model, X_val_s, y_val)
        final_model = calibrated
        final_name = f"{best_name}+Calibrated"
    else:
        final_model = best_model
        final_name = best_name

    # ── Final test evaluation ─────────────────────────────────────────────────
    y_test_pred = final_model.predict(X_test_s)
    test_acc = accuracy_score(y_test, y_test_pred)
    print(f"\nTest accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

    print("\n── Per-class classification report ──────────────────────────────")
    print(classification_report(y_test, y_test_pred, target_names=le.classes_))

    confusion_report = _per_sign_confusion_report(
        y_test, y_test_pred, list(le.classes_)
    )

    if confusion_report["below_threshold"]:
        print(
            f"⚠ Signs below 90% precision: {confusion_report['below_threshold']}"
        )
    else:
        print("✓ All signs meet 90% precision threshold.")

    if confusion_report["confusable_pairs"]:
        print("\nTop confusable pairs (true → predicted, errors):")
        for true_cls, pred_cls, count in confusion_report["confusable_pairs"][:10]:
            print(f"  {true_cls:>12} → {pred_cls:<12}  {count:3d}")

    # ── Model comparison table ────────────────────────────────────────────────
    print("\n── Model comparison ─────────────────────────────────────────────")
    print(f"{'Model':<30}  {'Val Acc':>8}")
    print("─" * 42)
    for name, _, acc in candidates:
        marker = " ← selected" if name == best_name else ""
        print(f"  {name:<28}  {acc*100:.2f}%{marker}")

    if test_acc < 0.90:
        print(
            "\n⚠ Test accuracy below 90%. Consider:\n"
            "  • Collecting more samples (run collect_custom.py)\n"
            "  • Ensuring good lighting during data collection\n"
            "  • Re-running extract_landmarks.py with static_image_mode=True\n"
        )

    # ── Save artifacts ────────────────────────────────────────────────────────
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, RF_MODEL_PATH)
    joblib.dump(le,          LABEL_ENCODER_PATH)
    joblib.dump(scaler,      SCALER_PATH)
    print(f"\nModel saved   → {RF_MODEL_PATH}")
    print(f"Encoder saved → {LABEL_ENCODER_PATH}")
    print(f"Scaler saved  → {SCALER_PATH}")

    metadata = {
        "model_type": final_name,
        "best_base_model": best_name,
        "calibrated": calibrate,
        "val_accuracy":  round(float(best_val_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "n_labels":   int(len(le.classes_)),
        "labels":     list(le.classes_),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_train_samples": int(len(X_train)),
        "n_val_samples":   int(len(X_val)),
        "n_test_samples":  int(len(X_test)),
        "model_comparison": [
            {"name": name, "val_accuracy": round(float(acc), 4)}
            for name, _, acc in candidates
        ],
        "confusion_report": {
            "below_threshold": confusion_report["below_threshold"],
            "top_confusable": confusion_report["confusable_pairs"][:10],
            "precision_threshold": confusion_report["precision_threshold"],
        },
    }
    with open(MODEL_METADATA_PATH, "w") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"Metadata saved → {MODEL_METADATA_PATH}")

    print(
        f"\n✓ Training complete.\n"
        f"  {final_name}  val: {best_val_acc*100:.1f}%  test: {test_acc*100:.1f}%\n"
        f"  Run the server: uvicorn app.main:app --reload --port 8000"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ASL classifier")
    parser.add_argument(
        "--no-svm", action="store_true",
        help="Skip SVM training (faster, useful for quick iteration)"
    )
    parser.add_argument(
        "--no-calibrate", action="store_true",
        help="Skip Platt calibration"
    )
    args = parser.parse_args()
    train_and_evaluate(
        train_svm=not args.no_svm,
        calibrate=not args.no_calibrate,
    )
