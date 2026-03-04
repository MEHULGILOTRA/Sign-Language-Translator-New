"""
One-shot bootstrap script for the Sign Language Translator.

Steps:
  1. Install Python dependencies
  2. Download ASL dataset (50+ signs)
  3. Extract MediaPipe landmarks
  4. Train and save model
  5. Print launch instructions

Usage:
    python setup.py
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent


def run(cmd: list[str], desc: str) -> bool:
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"\n✗ Step failed: {desc}")
        return False
    return True


def main() -> None:
    print("\n" + "="*60)
    print("  Sign Language Translator — Bootstrap Setup")
    print("="*60)

    steps = [
        (
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            "Step 1/4: Installing Python dependencies"
        ),
        (
            [sys.executable, "scripts/download_dataset.py"],
            "Step 2/4: Downloading ASL sign dataset (50+ signs)"
        ),
        (
            [sys.executable, "scripts/extract_landmarks.py"],
            "Step 3/4: Extracting MediaPipe hand landmarks"
        ),
        (
            [sys.executable, "scripts/train_model.py"],
            "Step 4/4: Training RandomForest classifier"
        ),
    ]

    for cmd, desc in steps:
        if not run(cmd, desc):
            print("\n⚠  Setup incomplete. Check the error above and re-run.")
            sys.exit(1)

    print("\n" + "="*60)
    print("  ✓ Setup complete!")
    print("="*60)
    print("\nTo start the web server:")
    print("    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000")
    print("\nThen open:  http://localhost:8000")
    print("\nTo test the webcam standalone (no server needed):")
    print("    python scripts/test_webcam.py")
    print("\nTo collect more custom samples:")
    print("    python scripts/collect_custom.py --labels Hello ThankYou")
    print("\nTo re-train after adding more data:")
    print("    python scripts/extract_landmarks.py && python scripts/train_model.py")
    print()


if __name__ == "__main__":
    main()
