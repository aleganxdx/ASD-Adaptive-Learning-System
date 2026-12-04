import csv
import hashlib
import json
import os
from collections import Counter

import cv2
import soundfile as sf

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VOICE_MANIFEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "voice", "manifests")
VIDEO_DIR = os.path.join(PROJECT_ROOT, "dataset", "voice_raw", "CREMA-D", "VideoFlash")
OUT_DIR = os.path.join(PROJECT_ROOT, "dataset", "multimodal", "manifests")

CREMA_CODE_TO_CANON = {
    "ANG": "Angry",
    "HAP": "Happy",
    "NEU": "Neutral",
    "SAD": "Sad",
}


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_video(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, _ = cap.read()
    cap.release()
    if not ok or frame_count <= 0 or fps <= 0.0:
        raise RuntimeError(f"Corrupted/empty video: {path}")
    return {
        "video_fps": round(fps, 3),
        "video_frames": frame_count,
        "video_duration_sec": round(frame_count / fps, 4),
    }


def build_split(split_name: str, voice_csv: str):
    rows = []
    missing_pairs = []
    corrupted = []

    with open(voice_csv, "r", encoding="utf-8") as f:
        voice_rows = [r for r in csv.DictReader(f) if r["dataset"] == "crema_d"]

    for r in voice_rows:
        rec_id = r["utterance_id"]
        parts = rec_id.split("_")
        orig_code = parts[2] if len(parts) >= 3 else ""
        canon_emo = CREMA_CODE_TO_CANON.get(orig_code)
        if canon_emo is None or canon_emo.lower() != r["emotion"].lower():
            corrupted.append({"recording_id": rec_id, "reason": "label_mismatch"})
            continue

        audio_abs = os.path.join(PROJECT_ROOT, r["audio_path"])
        video_abs = os.path.join(VIDEO_DIR, f"{rec_id}.flv")
        if not os.path.exists(audio_abs):
            missing_pairs.append({"recording_id": rec_id, "reason": "missing_audio"})
            continue
        if not os.path.exists(video_abs):
            missing_pairs.append({"recording_id": rec_id, "reason": "missing_video"})
            continue

        try:
            vmeta = inspect_video(video_abs)
            info = sf.info(audio_abs)
            audio_dur = round(float(info.frames) / float(info.samplerate), 4)
        except Exception as exc:
            corrupted.append({"recording_id": rec_id, "reason": str(exc)})
            continue

        rows.append({
            "recording_id": rec_id,
            "speaker_id": r["speaker_id"],
            "audio_path": r["audio_path"],
            "video_path": os.path.relpath(video_abs, PROJECT_ROOT).replace("\\", "/"),
            "ground_truth_emotion": canon_emo,
            "original_emotion_label": orig_code,
            "intensity": r["intensity"],
            "audio_duration_sec": audio_dur,
            "video_duration_sec": vmeta["video_duration_sec"],
            "video_fps": vmeta["video_fps"],
            "video_frames": vmeta["video_frames"],
            "split": split_name,
            "audio_sha256": r["file_sha256"],
            "video_sha256": file_sha256(video_abs),
            "pairing_status": "verified",
        })

    return rows, missing_pairs, corrupted


def write_csv(path: str, rows: list[dict]):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    val_rows, val_missing, val_corr = build_split(
        "validation", os.path.join(VOICE_MANIFEST_DIR, "validation.csv")
    )
    dev_rows, dev_missing, dev_corr = build_split(
        "development_eval", os.path.join(VOICE_MANIFEST_DIR, "development_eval.csv")
    )

    # Leakage checks
    val_spk = {r["speaker_id"] for r in val_rows}
    dev_spk = {r["speaker_id"] for r in dev_rows}
    val_aud = {r["audio_sha256"] for r in val_rows}
    dev_aud = {r["audio_sha256"] for r in dev_rows}
    val_vid = {r["video_sha256"] for r in val_rows}
    dev_vid = {r["video_sha256"] for r in dev_rows}

    spk_overlap = len(val_spk & dev_spk)
    aud_overlap = len(val_aud & dev_aud)
    vid_overlap = len(val_vid & dev_vid)
    assert spk_overlap == 0, f"Speaker overlap: {spk_overlap}"
    assert aud_overlap == 0, f"Audio hash overlap: {aud_overlap}"
    assert vid_overlap == 0, f"Video hash overlap: {vid_overlap}"

    write_csv(os.path.join(OUT_DIR, "validation_pairs.csv"), val_rows)
    write_csv(os.path.join(OUT_DIR, "development_eval_pairs.csv"), dev_rows)
    write_csv(os.path.join(OUT_DIR, "pairing_audit.csv"), val_rows + dev_rows)

    summary = {
        "ground_truth_definition": "Intended acted emotion label from CREMA-D filename (ANG/HAP/NEU/SAD mapped to Angry/Happy/Neutral/Sad)",
        "validation": {
            "pairs": len(val_rows),
            "speakers": len(val_spk),
            "by_emotion": dict(Counter(r["ground_truth_emotion"] for r in val_rows)),
            "missing_pairs": val_missing,
            "corrupted": val_corr,
        },
        "development_eval": {
            "pairs": len(dev_rows),
            "speakers": len(dev_spk),
            "by_emotion": dict(Counter(r["ground_truth_emotion"] for r in dev_rows)),
            "missing_pairs": dev_missing,
            "corrupted": dev_corr,
        },
        "leakage_checks": {
            "speaker_overlap": spk_overlap,
            "audio_sha256_overlap": aud_overlap,
            "video_sha256_overlap": vid_overlap,
        },
    }
    with open(os.path.join(OUT_DIR, "pairing_audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
