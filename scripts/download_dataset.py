"""
Download ASL sign language images from public sources.

Signs covered (51 total):
  - Alphabet: A-Z (26)
  - Numbers:  0-9 (10)
  - Words:    Hello, ThankYou, Please, Sorry, Yes, No, ILoveYou,
              Good, Bad, Help, More, Stop, Eat, Drink, Where (15)

Usage:
    python scripts/download_dataset.py
"""

import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

# ── Resolve project root regardless of invocation directory ──────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    ALL_LABELS,
    ALPHA_LABELS,
    ASL_ALPHABET_ZIP_URL,
    DATA_DIR,
    MIN_SAMPLES,
    NUMBER_LABELS,
    SAMPLES_PER_CLASS,
    SIGN_GESTURE_ZIP_URL,
    WORD_LABELS,
)


def stream_download(url: str, dest: Path, desc: str = "Downloading") -> None:
    """Stream-download a URL to *dest* with a tqdm progress bar."""
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as fh, tqdm(
        total=total, unit="B", unit_scale=True, desc=desc
    ) as bar:
        for chunk in resp.iter_content(chunk_size=8192):
            fh.write(chunk)
            bar.update(len(chunk))


def extract_asl_alphabet(zip_path: Path, data_dir: Path) -> dict:
    """
    Extract A-Z images from the Modified-ASL-Dataset ZIP.

    ZIP internal structure:
      Modified-ASL-Dataset-master/asl_alphabet_train/<LABEL>/<LABEL><N>.jpg
    """
    counts: dict[str, int] = {}
    print("Extracting A–Z alphabet images…")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for member in tqdm(members, desc="Extracting"):
            parts = Path(member).parts
            # Expect at least 4 path components and a file (not a directory entry)
            if len(parts) < 4 or member.endswith("/"):
                continue
            label = parts[2]  # e.g. "A"
            if label not in ALPHA_LABELS:
                continue
            dest_dir = data_dir / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            filename = parts[-1]
            dest_file = dest_dir / filename
            if dest_file.exists():
                continue
            with zf.open(member) as src, open(dest_file, "wb") as dst:
                shutil.copyfileobj(src, dst)
            counts[label] = counts.get(label, 0) + 1
    return counts


def extract_digit_signs(zip_path: Path, data_dir: Path) -> dict:
    """
    Extract 0-9 sign images from the Sign-Language-Digits-Dataset ZIP.

    ZIP internal structure:
      Sign-Language-Digits-Dataset-master/Dataset/<N>/<N>_<idx>.JPG
    """
    counts: dict[str, int] = {}
    print("Extracting 0–9 digit images…")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for member in tqdm(members, desc="Extracting digits"):
            parts = Path(member).parts
            if len(parts) < 4 or member.endswith("/"):
                continue
            # parts[2] should be the digit folder name
            folder = parts[2]
            if folder not in NUMBER_LABELS:
                continue
            dest_dir = data_dir / folder
            dest_dir.mkdir(parents=True, exist_ok=True)
            filename = parts[-1]
            dest_file = dest_dir / filename
            if dest_file.exists():
                continue
            with zf.open(member) as src, open(dest_file, "wb") as dst:
                shutil.copyfileobj(src, dst)
            counts[folder] = counts.get(folder, 0) + 1
    return counts


def download_word_signs_from_wlasl(data_dir: Path) -> dict:
    """
    Download a subset of word-sign frames from the WLASL public dataset JSON.

    WLASL_v0.3.json maps gloss → list of video entries with frame URLs.
    We download up to SAMPLES_PER_CLASS JPEG frames per target word.
    """
    print("Fetching WLASL index JSON…")
    try:
        from config import WLASL_JSON_URL

        resp = requests.get(WLASL_JSON_URL, timeout=30)
        resp.raise_for_status()
        wlasl_data = resp.json()
    except Exception as exc:
        print(f"  Could not fetch WLASL JSON: {exc}")
        return {}

    # Build a lookup: gloss (uppercase) → entries list
    gloss_map: dict[str, list] = {
        entry["gloss"].upper(): entry["instances"] for entry in wlasl_data
    }

    counts: dict[str, int] = {}
    target_glosses = {w.upper(): w for w in WORD_LABELS}

    for gloss_upper, word_label in target_glosses.items():
        dest_dir = data_dir / word_label
        existing = len(list(dest_dir.glob("*.jpg"))) if dest_dir.exists() else 0
        if existing >= MIN_SAMPLES:
            print(f"  {word_label}: already has {existing} images, skipping")
            counts[word_label] = existing
            continue

        instances = gloss_map.get(gloss_upper, [])
        if not instances:
            print(f"  {word_label}: not found in WLASL, will need webcam collection")
            continue

        dest_dir.mkdir(parents=True, exist_ok=True)
        saved = existing
        for inst in tqdm(instances, desc=f"  {word_label}", leave=False):
            if saved >= SAMPLES_PER_CLASS:
                break
            # WLASL provides frame URLs in "url" or individual frame image links
            frame_url = inst.get("url", "")
            if not frame_url or "youtube" in frame_url:
                # Skip YouTube links (require yt-dlp); only use direct image URLs
                continue
            try:
                img_resp = requests.get(frame_url, timeout=10)
                img_resp.raise_for_status()
                fname = dest_dir / f"{word_label}_{saved:04d}.jpg"
                fname.write_bytes(img_resp.content)
                saved += 1
            except Exception:
                pass  # Skip unavailable frames silently
        counts[word_label] = saved
    return counts


def write_manifest(data_dir: Path, extra_counts: dict) -> None:
    """Write a JSON manifest recording image counts per label."""
    manifest: dict = {"sources": [], "labels": {}}
    for label in ALL_LABELS:
        label_dir = data_dir / label
        if label_dir.exists():
            n = len(list(label_dir.glob("*.*")))
        else:
            n = extra_counts.get(label, 0)
        manifest["labels"][label] = n

    manifest["sources"] = [
        ASL_ALPHABET_ZIP_URL,
        SIGN_GESTURE_ZIP_URL,
        "https://github.com/dxli94/WLASL",
    ]

    with open(data_dir / "download_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Manifest written to {data_dir / 'download_manifest.json'}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = PROJECT_ROOT / "_tmp_downloads"
    tmp_dir.mkdir(exist_ok=True)

    all_counts: dict[str, int] = {}

    # ── Step 1: Download & extract A-Z ──────────────────────────────────────
    alpha_zip = tmp_dir / "asl_alphabet.zip"
    alpha_missing = [
        l for l in ALPHA_LABELS if not (DATA_DIR / l).exists() or
        len(list((DATA_DIR / l).glob("*.*"))) < MIN_SAMPLES
    ]
    if alpha_missing:
        if not alpha_zip.exists():
            print("Downloading ASL Alphabet dataset (A–Z)…")
            try:
                stream_download(ASL_ALPHABET_ZIP_URL, alpha_zip, "ASL Alphabet")
            except Exception as exc:
                print(f"  Download failed: {exc}")
                alpha_zip = None
        if alpha_zip and alpha_zip.exists():
            counts = extract_asl_alphabet(alpha_zip, DATA_DIR)
            all_counts.update(counts)
    else:
        print("A–Z images already present, skipping download.")

    # ── Step 2: Download & extract 0-9 ──────────────────────────────────────
    digit_zip = tmp_dir / "sign_digits.zip"
    digit_missing = [
        l for l in NUMBER_LABELS if not (DATA_DIR / l).exists() or
        len(list((DATA_DIR / l).glob("*.*"))) < MIN_SAMPLES
    ]
    if digit_missing:
        if not digit_zip.exists():
            print("Downloading Sign Language Digits dataset (0–9)…")
            try:
                stream_download(SIGN_GESTURE_ZIP_URL, digit_zip, "Digit Signs")
            except Exception as exc:
                print(f"  Download failed: {exc}")
                digit_zip = None
        if digit_zip and digit_zip.exists():
            counts = extract_digit_signs(digit_zip, DATA_DIR)
            all_counts.update(counts)
    else:
        print("0–9 images already present, skipping download.")

    # ── Step 3: Download word signs via WLASL ───────────────────────────────
    word_missing = [
        w for w in WORD_LABELS if not (DATA_DIR / w).exists() or
        len(list((DATA_DIR / w).glob("*.*"))) < MIN_SAMPLES
    ]
    if word_missing:
        counts = download_word_signs_from_wlasl(DATA_DIR)
        all_counts.update(counts)
    else:
        print("Word sign images already present, skipping WLASL download.")

    # ── Step 4: Write manifest ───────────────────────────────────────────────
    write_manifest(DATA_DIR, all_counts)

    # ── Step 5: Report missing labels ───────────────────────────────────────
    print("\n── Dataset summary ──────────────────────────────────────────────")
    missing_labels = []
    for label in ALL_LABELS:
        label_dir = DATA_DIR / label
        n = len(list(label_dir.glob("*.*"))) if label_dir.exists() else 0
        status = "✓" if n >= MIN_SAMPLES else f"✗ (only {n})"
        print(f"  {label:<12} {n:>5} images  {status}")
        if n < MIN_SAMPLES:
            missing_labels.append(label)

    if missing_labels:
        labels_str = " ".join(missing_labels)
        print(
            f"\n⚠ Labels with <{MIN_SAMPLES} images: {labels_str}\n"
            f"  Run:  python scripts/collect_custom.py --labels {labels_str}"
        )
    else:
        print("\n✓ All 51 labels have sufficient images.")

    # Clean up tmp downloads to save disk space
    try:
        shutil.rmtree(tmp_dir)
    except Exception:
        pass


if __name__ == "__main__":
    main()
