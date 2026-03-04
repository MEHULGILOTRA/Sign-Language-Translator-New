import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    ALL_LABELS,
    DATA_DIR,
    HAND_LANDMARKER_PATH,
    HAND_LANDMARKER_URL,
    LANDMARKS_DIR,
    MIN_SAMPLES,
    NOISE_AUGMENTATION_COPIES,
    NOISE_STD,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def _ensure_model() -> None:
    if HAND_LANDMARKER_PATH.exists():
        return
    import urllib.request
    print(f"Downloading HandLandmarker model to {HAND_LANDMARKER_PATH} …")
    HAND_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH)
    print("Download complete.")


def _normalize_landmarks(coords: np.ndarray) -> np.ndarray:
    coords = coords - coords[0]
    scale = np.max(np.abs(coords)) + 1e-6
    return (coords / scale).flatten()


def extract_features_from_image(img_path: Path, landmarker, mp, cv2) -> np.ndarray | None:
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.hand_landmarks:
        return None
    lm = result.hand_landmarks[0]
    coords = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    return _normalize_landmarks(coords)


def augment(features: np.ndarray, n_copies: int, noise_std: float) -> list[np.ndarray]:
    result = [features]
    for _ in range(n_copies):
        noisy = features + np.random.normal(0, noise_std, features.shape).astype(np.float32)
        result.append(noisy)
    return result


def main() -> None:
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
    except ImportError as e:
        print(f"Missing dependency: {e}\nRun: pip install mediapipe opencv-python")
        sys.exit(1)

    _ensure_model()
    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_LANDMARKER_PATH)),
        running_mode=VisionTaskRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )

    all_rows: list[dict] = []
    skipped_total = 0

    with HandLandmarker.create_from_options(options) as landmarker:
        for label in ALL_LABELS:
            label_dir = DATA_DIR / label
            if not label_dir.exists():
                print(f"  ✗ {label:<12} — directory not found, skipping")
                continue

            image_paths = sorted(label_dir.glob("*.*"))
            if len(image_paths) < MIN_SAMPLES:
                print(f"  ✗ {label:<12} — only {len(image_paths)} images (< {MIN_SAMPLES}), skipping")
                continue

            detected = 0
            skipped = 0
            label_rows: list[dict] = []

            for img_path in tqdm(image_paths, desc=f"  {label}", leave=False):
                features = extract_features_from_image(img_path, landmarker, mp, cv2)
                if features is None:
                    skipped += 1
                    continue
                detected += 1
                for aug_feat in augment(features, NOISE_AUGMENTATION_COPIES, NOISE_STD):
                    row = {f"f{i}": float(v) for i, v in enumerate(aug_feat)}
                    row["label"] = label
                    label_rows.append(row)

            skipped_total += skipped
            print(
                f"  ✓ {label:<12} {detected:>4} detected  "
                f"{skipped:>4} skipped  "
                f"{len(label_rows):>6} rows (with augmentation)"
            )
            all_rows.extend(label_rows)

    if not all_rows:
        print("No landmarks extracted. Make sure data/ contains images.")
        sys.exit(1)

    df = pd.DataFrame(all_rows)
    print(f"\nTotal rows before split: {len(df)}")

    train_rows, val_rows, test_rows = [], [], []
    for label, group in df.groupby("label"):
        n = len(group)
        shuffled = group.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        train_rows.append(shuffled.iloc[:n_train])
        val_rows.append(shuffled.iloc[n_train: n_train + n_val])
        test_rows.append(shuffled.iloc[n_train + n_val:])

    df_train = pd.concat(train_rows).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df_val   = pd.concat(val_rows).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df_test  = pd.concat(test_rows).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    df_train.to_csv(LANDMARKS_DIR / "landmarks_train.csv", index=False)
    df_val.to_csv(LANDMARKS_DIR / "landmarks_val.csv", index=False)
    df_test.to_csv(LANDMARKS_DIR / "landmarks_test.csv", index=False)

    print(
        f"\n── Landmark extraction complete ──────────────────────────────────\n"
        f"  Train: {len(df_train):>7} rows  →  {LANDMARKS_DIR / 'landmarks_train.csv'}\n"
        f"  Val:   {len(df_val):>7} rows  →  {LANDMARKS_DIR / 'landmarks_val.csv'}\n"
        f"  Test:  {len(df_test):>7} rows  →  {LANDMARKS_DIR / 'landmarks_test.csv'}\n"
        f"  Total skipped (no hand detected): {skipped_total}"
    )


if __name__ == "__main__":
    main()
