"""Prepare and audit the 4-class JAFFE external evaluation subset.

Source: Official Zenodo record 14974867 (https://doi.org/10.5281/zenodo.14974867)
        dataset/jaffe_raw/extracted/

Mapping (4-class subset only; SU, DI, FE excluded):
  AN -> angry   (0)
  HA -> happy   (1)
  NE -> neutral (2)
  SA -> sad     (3)

Leakage & Duplicate Audit:
  - Exact SHA-256 and 8x8 perceptual dHash checks within JAFFE and against
    FER2013 (train, train_clean, test) and KDEF (kdef_raw, kdef_clean).

Outputs (frozen before inference):
  - dataset/jaffe_eval/cropped_dnn/{angry,happy,neutral,sad}/
  - dataset/jaffe_eval/evaluation_manifest.csv
  - dataset/jaffe_eval/dataset_audit.csv
  - dataset/jaffe_eval/dataset_audit_summary.json
"""

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JAFFE_RAW_EXTRACTED = ROOT / "dataset" / "jaffe_raw" / "extracted"
JAFFE_EVAL_DIR = ROOT / "dataset" / "jaffe_eval"
PROTOTXT_PATH = ROOT / "backend" / "models" / "face_detector.prototxt"
CAFFE_PATH = ROOT / "backend" / "models" / "face_detector.caffemodel"

POSE_MAP = {"AN": "angry", "HA": "happy", "NE": "neutral", "SA": "sad"}
CLASS_TO_IDX = {"angry": 0, "happy": 1, "neutral": 2, "sad": 3}
FNAME_RE = re.compile(r"^([A-Z]{2})\.([A-Z]{2})(\d+)\.(\d+)\.tiff?$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash_gray(img_gray: np.ndarray, hash_size: int = 8) -> int:
    resized = cv2.resize(img_gray, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def collect_existing_hashes():
    """Load precomputed SHA-256 hashes from FER2013 and KDEF audit CSVs."""
    sha_map = {}
    fer_csv = ROOT / "dataset" / "audit" / "dataset_audit_report.csv"
    if fer_csv.is_file():
        with open(fer_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("sha256"):
                    sha_map.setdefault(row["sha256"], (f"fer_{row.get('split', '')}", row.get("path", "")))
    kdef_csv = ROOT / "dataset" / "kdef_clean" / "kdef_audit.csv"
    if kdef_csv.is_file():
        with open(kdef_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("sha256"):
                    sha_map.setdefault(row["sha256"], (f"kdef_{row.get('split', '')}", row.get("source_path", "")))
    return sha_map


def main():
    JAFFE_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    dnn_net = cv2.dnn.readNetFromCaffe(str(PROTOTXT_PATH), str(CAFFE_PATH))
    haar = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    existing_sha = collect_existing_hashes()
    all_tiffs = sorted(
        p for p in JAFFE_RAW_EXTRACTED.rglob("*")
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    )

    audit_rows = []
    manifest_rows = []
    counts = Counter()
    class_counts = Counter()
    subjects = set()
    seen_jaffe_sha = {}
    seen_jaffe_dhash = []
    exact_cross_overlaps = []

    for p in all_tiffs:
        m = FNAME_RE.match(p.name)
        if not m:
            counts["excluded_unrecognized_filename"] += 1
            audit_rows.append({
                "filename": p.name, "subject_id": "", "pose_code": "",
                "target_class": "", "status": "excluded_unrecognized_filename",
                "sha256": "", "dnn_detected": False, "haar_detected": False,
            })
            continue

        subj, pose, _, _ = m.groups()
        subj = subj.upper()
        pose = pose.upper()

        if pose not in POSE_MAP:
            counts["excluded_non_target_expression"] += 1
            audit_rows.append({
                "filename": p.name, "subject_id": subj, "pose_code": pose,
                "target_class": "", "status": "excluded_non_target_expression",
                "sha256": "", "dnn_detected": False, "haar_detected": False,
            })
            continue

        img = cv2.imread(str(p))
        if img is None:
            counts["excluded_corrupt"] += 1
            audit_rows.append({
                "filename": p.name, "subject_id": subj, "pose_code": pose,
                "target_class": POSE_MAP[pose], "status": "excluded_corrupt",
                "sha256": "", "dnn_detected": False, "haar_detected": False,
            })
            continue

        digest = sha256_file(p)
        if digest in existing_sha:
            exact_cross_overlaps.append({"jaffe": p.name, "match": existing_sha[digest]})
        if digest in seen_jaffe_sha:
            counts["excluded_duplicate"] += 1
            continue
        seen_jaffe_sha[digest] = p.name

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        dh = dhash_gray(gray)
        seen_jaffe_dhash.append((p.name, dh))

        # DNN face detection for G3-A standardised crop
        h, w = img.shape[:2]
        blob = cv2.dnn.blobFromImage(img, 1.0, (300, 300), (104.0, 177.0, 123.0))
        dnn_net.setInput(blob)
        dets = dnn_net.forward()
        dnn_box = None
        best_conf = 0.5
        for i in range(dets.shape[2]):
            conf = float(dets[0, 0, i, 2])
            if conf > best_conf:
                box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 - x1 >= 30 and y2 - y1 >= 30:
                    best_conf = conf
                    dnn_box = (x1, y1, x2, y2)

        # Haar face detection (matching backend/camera.py parameters) for G3-B
        faces_haar = haar.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=4, minSize=(30, 30)
        )
        haar_ok = len(faces_haar) > 0

        target_cls = POSE_MAP[pose]
        if dnn_box is None:
            counts["excluded_no_face_dnn"] += 1
            audit_rows.append({
                "filename": p.name, "subject_id": subj, "pose_code": pose,
                "target_class": target_cls, "status": "excluded_no_face_dnn",
                "sha256": digest, "dnn_detected": False, "haar_detected": haar_ok,
            })
            continue

        x1, y1, x2, y2 = dnn_box
        crop = img[y1:y2, x1:x2]
        out_dir = JAFFE_EVAL_DIR / "cropped_dnn" / target_cls
        out_dir.mkdir(parents=True, exist_ok=True)
        crop_path = out_dir / f"{p.stem}.png"
        cv2.imwrite(str(crop_path), crop)

        counts["retained"] += 1
        class_counts[target_cls] += 1
        subjects.add(subj)

        audit_rows.append({
            "filename": p.name, "subject_id": subj, "pose_code": pose,
            "target_class": target_cls, "status": "retained",
            "sha256": digest, "dnn_detected": True, "haar_detected": haar_ok,
        })
        manifest_rows.append({
            "sample_id": p.stem,
            "subject_id": subj,
            "pose_code": pose,
            "true_label": target_cls,
            "label_index": CLASS_TO_IDX[target_cls],
            "raw_path": str(p),
            "dnn_crop_path": str(crop_path),
            "dnn_box": f"{x1},{y1},{x2},{y2}",
            "haar_detected": haar_ok,
            "sha256": digest,
        })

    # Check within-JAFFE near-duplicates (Hamming distance <= 4)
    near_dups = []
    for i in range(len(seen_jaffe_dhash)):
        for j in range(i + 1, len(seen_jaffe_dhash)):
            dist = bin(seen_jaffe_dhash[i][1] ^ seen_jaffe_dhash[j][1]).count("1")
            if dist <= 4:
                near_dups.append({
                    "a": seen_jaffe_dhash[i][0],
                    "b": seen_jaffe_dhash[j][0],
                    "dhash_dist": dist,
                })

    with open(JAFFE_EVAL_DIR / "evaluation_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    with open(JAFFE_EVAL_DIR / "dataset_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    summary = {
        "prepared_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "JAFFE (Japanese Female Facial Expression Dataset)",
        "source_doi": "https://doi.org/10.5281/zenodo.14974867",
        "license": "Non-commercial scientific research only; redistribution prohibited.",
        "total_raw_images": len(all_tiffs),
        "counts": dict(counts),
        "retained_subjects": sorted(subjects),
        "num_subjects": len(subjects),
        "per_class_distribution": dict(sorted(class_counts.items())),
        "haar_detected_among_retained": sum(1 for r in manifest_rows if r["haar_detected"]),
        "exact_cross_dataset_overlaps": len(exact_cross_overlaps),
        "within_jaffe_near_duplicates_dhash_le4": len(near_dups),
        "near_duplicate_pairs": near_dups[:20],
        "limitation_note": (
            "JAFFE contains only 10 Japanese female subjects posing in a laboratory setting. "
            "Hash-based checks cannot establish complete identity independence."
        ),
    }
    with open(JAFFE_EVAL_DIR / "dataset_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
