"""Create a duplicate-cleaned training copy without changing source data.

Exact image files found in both train and test are excluded from the cleaned
training copy. Exact duplicates within train are collapsed to one file. If an
identical image has conflicting class labels, all train copies of that image
are excluded and listed in a CSV for manual review. The test directory is
read only and copied nowhere.

Run from the project root:
    python tools/clean_facial_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def images_by_hash(directory: Path):
    """Return image hash -> [(class name, path)] for immediate class folders."""
    result = defaultdict(list)
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset split not found: {directory}")
    for class_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                result[digest].append((class_dir.name.lower(), path))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "dataset" / "train")
    parser.add_argument("--test", type=Path, default=ROOT / "dataset" / "test")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dataset" / "train_clean",
        help="New output folder; it must not already exist.",
    )
    args = parser.parse_args()

    train = images_by_hash(args.train)
    test = images_by_hash(args.test)
    if args.output.exists():
        raise FileExistsError(
            f"Output already exists: {args.output}\n"
            "Choose another --output path or review/remove that generated folder first."
        )

    test_hashes = set(test)
    kept_hashes = set()
    overlap_removed = 0
    within_train_duplicates_removed = 0
    conflicting_hashes = []
    manifest_rows = []

    for digest, entries in train.items():
        train_labels = sorted({label for label, _ in entries})
        test_labels = sorted({label for label, _ in test.get(digest, [])})
        is_test_overlap = digest in test_hashes
        conflict = len(set(train_labels + test_labels)) > 1

        if conflict:
            conflicting_hashes.append(digest)
        if is_test_overlap:
            overlap_removed += len(entries)
        if len(entries) > 1:
            within_train_duplicates_removed += len(entries) - 1

        # Never train on an image also in test, or on an exact image assigned
        # to multiple classes. For other duplicates, retain one copy.
        keep_one = not is_test_overlap and not conflict
        if keep_one:
            label, source = entries[0]
            target = args.output / label / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            kept_hashes.add(digest)

        if is_test_overlap or conflict or len(entries) > 1:
            manifest_rows.append({
                "sha256": digest,
                "train_labels": ";".join(train_labels),
                "test_labels": ";".join(test_labels),
                "train_paths": ";".join(str(path) for _, path in entries),
                "also_in_test": str(is_test_overlap).lower(),
                "label_conflict": str(conflict).lower(),
                "train_copy_count": len(entries),
                "action": "excluded_conflicting_labels" if conflict else (
                    "excluded_train_test_overlap" if is_test_overlap else "kept_one_train_copy"
                ),
            })

    report_path = args.output.parent / f"{args.output.name}_audit.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["sha256", "train_labels", "test_labels", "train_paths", "also_in_test",
                  "label_conflict", "train_copy_count", "action"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Clean training copy: {args.output}")
    print(f"Audit CSV: {report_path}")
    print(f"Unique training images retained: {len(kept_hashes)}")
    print(f"Train copies excluded due to train/test overlap: {overlap_removed}")
    print(f"Repeated copies collapsed within train: {within_train_duplicates_removed}")
    print(f"Conflicting-label image hashes excluded for review: {len(conflicting_hashes)}")
    print("Original train and test files were not modified.")
    print("Review the audit CSV, especially rows marked label_conflict=true.")


if __name__ == "__main__":
    main()
