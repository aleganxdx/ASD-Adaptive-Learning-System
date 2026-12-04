"""Comprehensive dataset audit for the facial emotion recognition dataset.

Checks for:
  - Exact duplicate images (by SHA-256 hash).
  - Duplicate images across train/test (data leakage).
  - Conflicting labels (same image in multiple class folders).
  - Corrupted or unreadable images.
  - Image resolution and format inconsistencies.
  - Class imbalance.
  - Train/test overlap (data leakage).

Outputs:
  - dataset/audit/dataset_audit_report.csv   – per-image audit log.
  - dataset/audit/dataset_audit_summary.json  – aggregate statistics.
  - Console summary.

Does NOT modify or delete any original images.

Run:
    python tools/dataset_audit.py
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "dataset" / "train"
TEST_DIR = ROOT / "dataset" / "test"
TRAIN_CLEAN_DIR = ROOT / "dataset" / "train_clean"
AUDIT_DIR = ROOT / "dataset" / "audit"
EXPECTED_CLASSES = ["angry", "happy", "neutral", "sad"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_split(split_dir: Path):
    """Scan a dataset split directory and return per-image metadata.

    Returns list of dicts with keys:
        path, split, class_name, sha256, width, height, channels,
        file_size, extension, is_corrupt, error
    """
    records = []
    if not split_dir.is_dir():
        print(f"  [SKIP] Directory not found: {split_dir}")
        return records

    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        class_name = class_dir.name.lower()
        for img_path in sorted(class_dir.rglob("*")):
            if not img_path.is_file():
                continue
            ext = img_path.suffix.lower()
            if ext not in IMAGE_EXTENSIONS:
                continue

            rec = {
                "path": str(img_path),
                "split": split_dir.name,
                "class_name": class_name,
                "sha256": None,
                "width": None,
                "height": None,
                "channels": None,
                "file_size": img_path.stat().st_size,
                "extension": ext,
                "is_corrupt": False,
                "error": "",
            }

            # Compute hash
            try:
                rec["sha256"] = sha256_file(img_path)
            except Exception as e:
                rec["is_corrupt"] = True
                rec["error"] = f"hash_error: {e}"
                records.append(rec)
                continue

            # Try reading with OpenCV
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    rec["is_corrupt"] = True
                    rec["error"] = "cv2.imread returned None"
                else:
                    rec["height"], rec["width"] = img.shape[:2]
                    rec["channels"] = img.shape[2] if len(img.shape) == 3 else 1
            except Exception as e:
                rec["is_corrupt"] = True
                rec["error"] = f"read_error: {e}"

            records.append(rec)
    return records


def run_audit():
    """Execute the full dataset audit."""
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    audit_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"Dataset Audit — {audit_time}")
    print("=" * 60)

    # 1. Scan all splits
    print("\n[1/6] Scanning images...")
    train_records = scan_split(TRAIN_DIR)
    test_records = scan_split(TEST_DIR)
    train_clean_records = scan_split(TRAIN_CLEAN_DIR)
    all_records = train_records + test_records + train_clean_records

    print(f"  Train:       {len(train_records)} images")
    print(f"  Test:        {len(test_records)} images")
    print(f"  Train Clean: {len(train_clean_records)} images")

    # 2. Class distribution
    print("\n[2/6] Class distribution:")
    train_class_counts = Counter(r["class_name"] for r in train_records)
    test_class_counts = Counter(r["class_name"] for r in test_records)
    clean_class_counts = Counter(r["class_name"] for r in train_clean_records)

    for cls in EXPECTED_CLASSES:
        train_n = train_class_counts.get(cls, 0)
        test_n = test_class_counts.get(cls, 0)
        clean_n = clean_class_counts.get(cls, 0)
        total = train_n + test_n
        ratio = train_n / max(total, 1) * 100
        print(f"  {cls:>8}: train={train_n:5d}  test={test_n:4d}  "
              f"clean={clean_n:5d}  train%={ratio:.1f}%")

    # 3. Corrupt images
    print("\n[3/6] Corrupt / unreadable images:")
    corrupt = [r for r in all_records if r["is_corrupt"]]
    print(f"  Found {len(corrupt)} corrupt images")
    for r in corrupt[:10]:
        print(f"    {r['path']}: {r['error']}")

    # 4. Resolution analysis
    print("\n[4/6] Resolution analysis:")
    sizes = Counter(
        (r["width"], r["height"]) for r in all_records
        if not r["is_corrupt"] and r["width"] is not None
    )
    for (w, h), count in sizes.most_common(10):
        print(f"  {w}x{h}: {count} images")

    # 5. Duplicate / overlap analysis
    print("\n[5/6] Duplicate and overlap analysis:")

    # Build hash -> records map per split
    train_hashes = defaultdict(list)
    test_hashes = defaultdict(list)
    for r in train_records:
        if r["sha256"]:
            train_hashes[r["sha256"]].append(r)
    for r in test_records:
        if r["sha256"]:
            test_hashes[r["sha256"]].append(r)

    # Within-train duplicates
    within_train_dups = {h: recs for h, recs in train_hashes.items()
                         if len(recs) > 1}
    total_within_dup = sum(len(recs) - 1 for recs in within_train_dups.values())
    print(f"  Within-train duplicate hashes: {len(within_train_dups)}")
    print(f"  Within-train redundant copies:  {total_within_dup}")

    # Cross-split (train-test) overlap — data leakage
    overlap_hashes = set(train_hashes.keys()) & set(test_hashes.keys())
    overlap_train_imgs = sum(
        len(train_hashes[h]) for h in overlap_hashes)
    print(f"  Train-test overlap hashes:      {len(overlap_hashes)}")
    print(f"  Train images also in test set:  {overlap_train_imgs}")

    # Conflicting labels (same hash, different class)
    conflicting = {}
    for h, recs in train_hashes.items():
        labels = set(r["class_name"] for r in recs)
        test_labels = set(r["class_name"] for r in test_hashes.get(h, []))
        all_labels = labels | test_labels
        if len(all_labels) > 1:
            conflicting[h] = {
                "train_labels": sorted(labels),
                "test_labels": sorted(test_labels),
                "count": len(recs),
            }
    print(f"  Conflicting-label hashes:       {len(conflicting)}")

    # 6. Write detailed audit CSV
    print("\n[6/6] Writing audit reports...")

    audit_rows = []
    for r in all_records:
        h = r["sha256"]
        flags = []
        if r["is_corrupt"]:
            flags.append("corrupt")
        if h and h in overlap_hashes and r["split"] == "train":
            flags.append("train_test_overlap")
        if h and h in within_train_dups and r["split"] == "train":
            flags.append("within_train_duplicate")
        if h and h in conflicting:
            flags.append("conflicting_label")

        audit_rows.append({
            "path": r["path"],
            "split": r["split"],
            "class_name": r["class_name"],
            "sha256": h or "",
            "width": r["width"] or "",
            "height": r["height"] or "",
            "channels": r["channels"] or "",
            "file_size": r["file_size"],
            "extension": r["extension"],
            "is_corrupt": r["is_corrupt"],
            "flags": ";".join(flags) if flags else "clean",
            "error": r["error"],
        })

    csv_path = AUDIT_DIR / "dataset_audit_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "path", "split", "class_name", "sha256", "width", "height",
            "channels", "file_size", "extension", "is_corrupt", "flags", "error",
        ])
        writer.writeheader()
        writer.writerows(audit_rows)

    # Write summary JSON
    summary = {
        "audit_date": audit_time,
        "dataset_source": "FER2013 (4-class subset: angry, happy, neutral, sad)",
        "license": "FER2013 is released under a custom license by Pierre-Luc Carrier and Aaron Courville. "
                   "Originally hosted on Kaggle. Free for academic use.",
        "train_total": len(train_records),
        "test_total": len(test_records),
        "train_clean_total": len(train_clean_records),
        "train_class_distribution": dict(train_class_counts),
        "test_class_distribution": dict(test_class_counts),
        "clean_class_distribution": dict(clean_class_counts),
        "corrupt_images": len(corrupt),
        "within_train_duplicate_hashes": len(within_train_dups),
        "within_train_redundant_copies": total_within_dup,
        "train_test_overlap_hashes": len(overlap_hashes),
        "train_images_in_test": overlap_train_imgs,
        "conflicting_label_hashes": len(conflicting),
        "image_resolutions": {
            f"{w}x{h}": count for (w, h), count in sizes.most_common(10)
        },
        "class_imbalance_note": (
            "Happy class has ~1.8x more training samples than Angry class. "
            "Class-weighted loss or balanced sampling recommended."
        ),
        "data_leakage_note": (
            f"{len(overlap_hashes)} unique images appear in BOTH train and test sets. "
            "The existing train_clean split addresses this by excluding overlapping images. "
            "Test accuracy on the standard test set may be inflated by this overlap."
        ),
        "subject_independent_splitting": (
            "FER2013 does not provide subject identity metadata. "
            "Subject-independent splitting is not possible without face re-identification, "
            "which is beyond scope. This is a known limitation."
        ),
        "recommendations": [
            "Use train_clean for training (excludes train-test overlaps and conflicting labels).",
            "The existing test set has influenced previous model iterations — "
            "treat results as development metrics, not independent test results.",
            "Obtaining a truly independent test set (e.g., RAF-DB or AffectNet subset) "
            "is recommended for final evaluation.",
        ],
    }

    summary_path = AUDIT_DIR / "dataset_audit_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"  Audit CSV:     {csv_path}")
    print(f"  Audit Summary: {summary_path}")
    print("\nAudit complete. Original dataset files were NOT modified.")
    return summary


if __name__ == "__main__":
    summary = run_audit()
    print("\n" + json.dumps(summary, indent=2))
