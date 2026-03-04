"""
Webcam-based data collector for any missing or low-sample sign labels.

Usage:
    # Collect all labels that are below the target sample count
    python scripts/collect_custom.py

    # Collect specific labels only
    python scripts/collect_custom.py --labels Hello ThankYou 0 1 2
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ALL_LABELS, DATA_DIR, MIN_SAMPLES, SAMPLES_PER_CLASS


def _count_images(label_dir: Path) -> int:
    if not label_dir.exists():
        return 0
    return len(list(label_dir.glob("*.*")))


def collect_sign(label: str, target: int = SAMPLES_PER_CLASS) -> None:
    """Capture *target* webcam frames for *label* and save to data/<label>/."""
    try:
        import cv2
    except ImportError:
        print("opencv-python is required. Install with: pip install opencv-python")
        sys.exit(1)

    label_dir = DATA_DIR / label
    label_dir.mkdir(parents=True, exist_ok=True)
    existing = _count_images(label_dir)

    if existing >= target:
        print(f"  {label}: already has {existing}/{target} samples, skipping")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  Could not open webcam (device 0). Skipping.")
        return

    print(f"\n{'='*50}")
    print(f" Sign: {label}")
    print(f" Existing: {existing}  Target: {target}")
    print(f" Get into position and hold the sign.")
    print(f" Press 'q' at any time to stop early.")
    print(f"{'='*50}")

    # Countdown
    for remaining in range(3, 0, -1):
        ret, frame = cap.read()
        if ret:
            cv2.putText(
                frame, f"Starting in {remaining}...",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3
            )
            cv2.imshow(f"Collecting: {label}", frame)
            cv2.waitKey(1000)

    count = existing
    frame_idx = 0
    while count < target:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        # Save every 2nd frame to reduce near-duplicates
        if frame_idx % 2 == 0:
            fname = label_dir / f"{label}_{count:04d}.jpg"
            cv2.imwrite(str(fname), frame)
            count += 1

        # Overlay info
        display = frame.copy()
        cv2.rectangle(display, (0, 0), (400, 70), (0, 0, 0), -1)
        cv2.putText(
            display, f"{label}: {count}/{target}",
            (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2
        )
        cv2.imshow(f"Collecting: {label}", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print(f"  Stopped early at {count} samples.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"  ✓ Saved {count} images to {label_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam sign data collector")
    parser.add_argument(
        "--labels",
        nargs="*",
        metavar="LABEL",
        help="Labels to collect (default: all that are below MIN_SAMPLES)",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=SAMPLES_PER_CLASS,
        help=f"Target samples per class (default: {SAMPLES_PER_CLASS})",
    )
    args = parser.parse_args()

    if args.labels:
        # Validate user-specified labels
        invalid = [l for l in args.labels if l not in ALL_LABELS]
        if invalid:
            print(f"Unknown labels: {invalid}")
            print(f"Valid labels: {ALL_LABELS}")
            sys.exit(1)
        labels_to_collect = args.labels
    else:
        # Auto-detect labels below minimum
        labels_to_collect = [
            l for l in ALL_LABELS
            if _count_images(DATA_DIR / l) < MIN_SAMPLES
        ]

    if not labels_to_collect:
        print("All labels already have sufficient samples.")
        return

    print(f"Will collect data for: {labels_to_collect}")
    for label in labels_to_collect:
        collect_sign(label, target=args.target)

    print("\n✓ Data collection complete.")


if __name__ == "__main__":
    main()
