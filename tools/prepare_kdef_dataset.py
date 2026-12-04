"""Prepare and audit a subject-independent 4-class KDEF dataset.

Source: Karolinska Directed Emotional Faces (KDEF)
        dataset/kdef_raw/KDEF_and_AKDEF/KDEF/ (excludes AKDEF averaged faces).

Mapping:
  AN -> angry
  HA -> happy
  NE -> neutral
  SA -> sad
  Excluded: AF (Afraid), DI (Disgusted), SU (Surprised)

Angles:
  Retained: S (Straight 0 deg), HL/HR (Half-left/right +-45 deg)
  Excluded: FL/FR (Full profile +-90 deg)

Splitting:
  Strict subject-independent, gender-stratified split across the 70 subjects
  (35 Female, 35 Male) with fixed SEED=20261125:
    - train: 48 subjects (24 F, 24 M)
    - val:    8 subjects ( 4 F,  4 M)
    - test:  14 subjects ( 7 F,  7 M)  [genuinely held-out, subject-independent]

Face Cropping:
  Uses the project's OpenCV DNN face detector (backend/models/face_detector.caffemodel)
  with Haar cascade fallback so crops match production webcam ROI framing.

Output:
  dataset/kdef_clean/{train,val,test}/{angry,happy,neutral,sad}/
  dataset/kdef_clean/kdef_audit.csv
  dataset/kdef_clean/kdef_audit_summary.json

Never modifies dataset/train/, dataset/test/, dataset/train_clean/, or dataset/kdef_raw/.
"""

import csv
import hashlib
import json
import os
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SEED = 20261125
ROOT = Path(__file__).resolve().parents[1]
KDEF_RAW_DIR = ROOT / "dataset" / "kdef_raw" / "KDEF_and_AKDEF" / "KDEF"
KDEF_CLEAN_DIR = ROOT / "dataset" / "kdef_clean"

PROTOTXT_PATH = ROOT / "backend" / "models" / "face_detector.prototxt"
CAFFE_PATH = ROOT / "backend" / "models" / "face_detector.caffemodel"

EXPRESSION_MAP = {
    "AN": "angry",
    "HA": "happy",
    "NE": "neutral",
    "SA": "sad",
}
RETAINED_ANGLES = {"S", "HL", "HR"}
FILENAME_RE = re.compile(r"^([AB])([FM])(\d{2})([A-Z]{2})(S|HL|HR|FL|FR)\.JPG$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_detectors():
    dnn_net = None
    if PROTOTXT_PATH.is_file() and CAFFE_PATH.is_file():
        dnn_net = cv2.dnn.readNetFromCaffe(str(PROTOTXT_PATH), str(CAFFE_PATH))
    haar = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    return dnn_net, haar


def detect_face_crop(img_bgr, dnn_net, haar):
    """Detect largest face ROI using DNN detector, falling back to Haar cascade."""
    h, w = img_bgr.shape[:2]
    if dnn_net is not None:
        blob = cv2.dnn.blobFromImage(img_bgr, 1.0, (300, 300), (104.0, 177.0, 123.0))
        dnn_net.setInput(blob)
        dets = dnn_net.forward()
        best_box = None
        best_conf = 0.5
        for i in range(dets.shape[2]):
            conf = float(dets[0, 0, i, 2])
            if conf > best_conf:
                box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 - x1 >= 40 and y2 - y1 >= 40:
                    best_conf = conf
                    best_box = (x1, y1, x2, y2)
        if best_box is not None:
            x1, y1, x2, y2 = best_box
            return img_bgr[y1:y2, x1:x2], "dnn"

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = haar.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(40, 40))
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        return img_bgr[y : y + fh, x : x + fw], "haar"
    return None, "none"


def main():
    if not KDEF_RAW_DIR.is_dir():
        raise FileNotFoundError(f"KDEF raw folder not found: {KDEF_RAW_DIR}")

    KDEF_CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    dnn_net, haar = load_detectors()

    # Build subject-independent, gender-stratified split across 70 subjects
    rng = random.Random(SEED)
    female_subjects = [f"F{i:02d}" for i in range(1, 36)]
    male_subjects = [f"M{i:02d}" for i in range(1, 36)]
    rng.shuffle(female_subjects)
    rng.shuffle(male_subjects)

    split_map = {}
    for s in female_subjects[:24] + male_subjects[:24]:
        split_map[s] = "train"
    for s in female_subjects[24:28] + male_subjects[24:28]:
        split_map[s] = "val"
    for s in female_subjects[28:] + male_subjects[28:]:
        split_map[s] = "test"

    audit_rows = []
    counts = Counter()
    split_class_counts = {sp: Counter() for sp in ("train", "val", "test")}
    detector_counts = Counter()
    seen_hashes = {}

    for img_path in sorted(KDEF_RAW_DIR.rglob("*.JPG")):
        m = FILENAME_RE.match(img_path.name)
        if not m:
            audit_rows.append({
                "source_path": str(img_path),
                "filename": img_path.name,
                "subject_id": "",
                "expression": "",
                "angle": "",
                "split": "",
                "status": "excluded_unrecognized_filename",
                "detector": "",
                "sha256": "",
            })
            counts["excluded_unrecognized_filename"] += 1
            continue

        session, gender, subj_num, expr_code, angle = m.groups()
        subject_id = f"{gender.upper()}{subj_num}"
        expr_code = expr_code.upper()
        angle = angle.upper()

        if expr_code not in EXPRESSION_MAP:
            audit_rows.append({
                "source_path": str(img_path),
                "filename": img_path.name,
                "subject_id": subject_id,
                "expression": expr_code,
                "angle": angle,
                "split": "",
                "status": "excluded_non_target_expression",
                "detector": "",
                "sha256": "",
            })
            counts["excluded_non_target_expression"] += 1
            continue

        if angle not in RETAINED_ANGLES:
            audit_rows.append({
                "source_path": str(img_path),
                "filename": img_path.name,
                "subject_id": subject_id,
                "expression": EXPRESSION_MAP[expr_code],
                "angle": angle,
                "split": "",
                "status": "excluded_profile_angle",
                "detector": "",
                "sha256": "",
            })
            counts["excluded_profile_angle"] += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            audit_rows.append({
                "source_path": str(img_path),
                "filename": img_path.name,
                "subject_id": subject_id,
                "expression": EXPRESSION_MAP[expr_code],
                "angle": angle,
                "split": "",
                "status": "excluded_corrupt",
                "detector": "",
                "sha256": "",
            })
            counts["excluded_corrupt"] += 1
            continue

        crop, det_used = detect_face_crop(img, dnn_net, haar)
        if crop is None:
            audit_rows.append({
                "source_path": str(img_path),
                "filename": img_path.name,
                "subject_id": subject_id,
                "expression": EXPRESSION_MAP[expr_code],
                "angle": angle,
                "split": "",
                "status": "excluded_no_face_detected",
                "detector": "none",
                "sha256": "",
            })
            counts["excluded_no_face_detected"] += 1
            continue

        digest = sha256_file(img_path)
        if digest in seen_hashes:
            audit_rows.append({
                "source_path": str(img_path),
                "filename": img_path.name,
                "subject_id": subject_id,
                "expression": EXPRESSION_MAP[expr_code],
                "angle": angle,
                "split": "",
                "status": "excluded_duplicate",
                "detector": det_used,
                "sha256": digest,
            })
            counts["excluded_duplicate"] += 1
            continue
        seen_hashes[digest] = str(img_path)

        split = split_map[subject_id]
        target_cls = EXPRESSION_MAP[expr_code]
        out_dir = KDEF_CLEAN_DIR / split / target_cls
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), crop)

        detector_counts[det_used] += 1
        split_class_counts[split][target_cls] += 1
        counts["retained"] += 1
        audit_rows.append({
            "source_path": str(img_path),
            "filename": img_path.name,
            "subject_id": subject_id,
            "expression": target_cls,
            "angle": angle,
            "split": split,
            "status": "retained",
            "detector": det_used,
            "sha256": digest,
        })

    audit_csv = KDEF_CLEAN_DIR / "kdef_audit.csv"
    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_path", "filename", "subject_id", "expression",
                "angle", "split", "status", "detector", "sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(audit_rows)

    summary = {
        "prepared_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "KDEF (Karolinska Directed Emotional Faces)",
        "citation": (
            "Lundqvist, D., Flykt, A., & Ohman, A. (1998). The Karolinska Directed "
            "Emotional Faces - KDEF, Karolinska Institutet, ISBN 91-630-7164-9."
        ),
        "seed": SEED,
        "total_raw_scanned": len(audit_rows),
        "counts": dict(counts),
        "detector_used": dict(detector_counts),
        "splits": {
            sp: {
                "total": sum(split_class_counts[sp].values()),
                "per_class": dict(sorted(split_class_counts[sp].items())),
            }
            for sp in ("train", "val", "test")
        },
        "subjects": {
            "train": sorted(s for s, sp in split_map.items() if sp == "train"),
            "val": sorted(s for s, sp in split_map.items() if sp == "val"),
            "test": sorted(s for s, sp in split_map.items() if sp == "test"),
        },
    }
    summary_json = KDEF_CLEAN_DIR / "kdef_audit_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "subjects"}, indent=2))


if __name__ == "__main__":
    main()
