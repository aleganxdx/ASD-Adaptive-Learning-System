import csv
import glob
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SEED = 20261127
EMOTION_TO_ID = {"angry": 0, "happy": 1, "neutral": 2, "sad": 3}
ID_TO_EMOTION = {v: k for k, v in EMOTION_TO_ID.items()}

CREMA_EMOTION_MAP = {
    "ANG": "angry",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
}

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CREMA_WAV_DIR = os.path.join(PROJECT_ROOT, "dataset", "voice_raw", "CREMA-D", "AudioWAV")
RAVDESS_DIR = os.path.join(PROJECT_ROOT, "dataset", "voice_raw", "RAVDESS")
BASELINE_PRED_CSV = os.path.join(PROJECT_ROOT, "eval_reports", "voice_emotion_predictions.csv")
MANIFEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "voice", "manifests")


def load_heldout_crema_speakers() -> set[str]:
    if not os.path.exists(BASELINE_PRED_CSV):
        return {str(a) for a in range(1074, 1092)}
    speakers = set()
    with open(BASELINE_PRED_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bn = os.path.basename(row["audio_path"])
            speakers.add(bn.split("_")[0])
    return speakers


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_audio(path: str) -> dict:
    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data_mono = np.mean(data, axis=1)
        channels = data.shape[1]
    else:
        data_mono = data
        channels = 1
    duration_sec = len(data_mono) / float(sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(np.square(data_mono)))) if len(data_mono) > 0 else 0.0
    if sr != 16000 and len(data_mono) > 0:
        g = math.gcd(16000, int(sr))
        data_16k = resample_poly(data_mono.astype(np.float32), 16000 // g, int(sr) // g).astype(np.float32)
    else:
        data_16k = data_mono.astype(np.float32)
    pcm_q = np.clip(np.round(data_16k * 32767.0), -32768, 32767).astype(np.int16)
    pcm_hash = hashlib.sha256(pcm_q.tobytes()).hexdigest()
    return {
        "sample_rate": int(sr),
        "channels": int(channels),
        "duration_sec": round(duration_sec, 4),
        "rms": round(rms, 6),
        "file_sha256": file_sha256(path),
        "pcm16k_sha256": pcm_hash,
    }


def scan_cremad(heldout_speakers: set[str]):
    wav_paths = sorted(glob.glob(os.path.join(CREMA_WAV_DIR, "*.wav")))
    if not wav_paths:
        raise FileNotFoundError(f"No CREMA-D WAV files found in {CREMA_WAV_DIR}")

    records = []
    excluded = Counter()
    for p in wav_paths:
        bn = os.path.basename(p)
        stem = os.path.splitext(bn)[0]
        parts = stem.split("_")
        if len(parts) < 4:
            excluded["malformed_filename"] += 1
            continue
        actor_id, sentence, emo_code, intensity = parts[0], parts[1], parts[2], parts[3]
        if emo_code not in CREMA_EMOTION_MAP:
            excluded[f"emotion_{emo_code}"] += 1
            continue
        emotion = CREMA_EMOTION_MAP[emo_code]
        try:
            meta = inspect_audio(p)
        except Exception:
            excluded["unreadable_audio"] += 1
            continue
        if meta["duration_sec"] < 0.1 or meta["rms"] <= 0.0:
            excluded["silent_or_short"] += 1
            continue

        records.append({
            "dataset": "crema_d",
            "speaker_id": f"crema_{actor_id}",
            "raw_speaker_id": actor_id,
            "emotion": emotion,
            "label_id": EMOTION_TO_ID[emotion],
            "utterance_id": stem,
            "intensity": intensity,
            "audio_path": os.path.relpath(p, PROJECT_ROOT).replace("\\", "/"),
            **meta,
        })
    return records, excluded


def scan_ravdess():
    wav_paths = sorted(glob.glob(os.path.join(RAVDESS_DIR, "**", "*.wav"), recursive=True))
    if not wav_paths:
        raise FileNotFoundError(f"No RAVDESS WAV files found in {RAVDESS_DIR}")

    records = []
    excluded = Counter()
    for p in wav_paths:
        bn = os.path.basename(p)
        stem = os.path.splitext(bn)[0]
        parts = stem.split("-")
        if len(parts) != 7:
            excluded["malformed_filename"] += 1
            continue
        modality, vocal_ch, emo_code, intensity, statement, repetition, actor_id = parts
        if modality != "03" or vocal_ch != "01":
            excluded[f"non_audio_speech_{modality}_{vocal_ch}"] += 1
            continue
        if emo_code not in RAVDESS_EMOTION_MAP:
            excluded[f"emotion_{emo_code}"] += 1
            continue
        emotion = RAVDESS_EMOTION_MAP[emo_code]
        try:
            meta = inspect_audio(p)
        except Exception:
            excluded["unreadable_audio"] += 1
            continue
        if meta["duration_sec"] < 0.1 or meta["rms"] <= 0.0:
            excluded["silent_or_short"] += 1
            continue

        records.append({
            "dataset": "ravdess",
            "speaker_id": f"ravdess_{actor_id}",
            "raw_speaker_id": actor_id,
            "emotion": emotion,
            "label_id": EMOTION_TO_ID[emotion],
            "utterance_id": stem,
            "intensity": intensity,
            "audio_path": os.path.relpath(p, PROJECT_ROOT).replace("\\", "/"),
            **meta,
        })
    return records, excluded


def assign_splits(crema_records, ravdess_records, heldout_crema_speakers: set[str]):
    rng = random.Random(SEED)

    # CREMA-D: heldout_crema_speakers -> development_eval
    crema_other_speakers = sorted({r["speaker_id"] for r in crema_records if r["raw_speaker_id"] not in heldout_crema_speakers})
    rng.shuffle(crema_other_speakers)
    n_crema_val = max(1, round(len(crema_other_speakers) * 0.15))
    crema_val_speakers = set(crema_other_speakers[:n_crema_val])
    crema_train_speakers = set(crema_other_speakers[n_crema_val:])

    # RAVDESS: 24 actors (01..24; odd=male, even=female). Hold out 6 actors (3M, 3F) for external_eval,
    # 4 actors (2M, 2F) for validation, 14 actors for train.
    rav_actors = sorted({r["raw_speaker_id"] for r in ravdess_records})
    rav_males = [a for a in rav_actors if int(a) % 2 == 1]
    rav_females = [a for a in rav_actors if int(a) % 2 == 0]
    rng.shuffle(rav_males)
    rng.shuffle(rav_females)

    rav_ext_raw = set(rav_males[:3] + rav_females[:3])
    rav_val_raw = set(rav_males[3:5] + rav_females[3:5])
    rav_train_raw = set(rav_males[5:] + rav_females[5:])

    splits = defaultdict(list)
    for r in crema_records:
        if r["raw_speaker_id"] in heldout_crema_speakers:
            r["split"] = "development_eval"
        elif r["speaker_id"] in crema_val_speakers:
            r["split"] = "validation"
        else:
            r["split"] = "train"
        splits[r["split"]].append(r)

    for r in ravdess_records:
        if r["raw_speaker_id"] in rav_ext_raw:
            r["split"] = "external_eval"
        elif r["raw_speaker_id"] in rav_val_raw:
            r["split"] = "validation"
        else:
            r["split"] = "train"
        splits[r["split"]].append(r)

    return splits


def verify_no_leakage(splits: dict):
    split_names = list(splits.keys())
    speaker_sets = {s: {r["speaker_id"] for r in splits[s]} for s in split_names}
    file_hash_sets = {s: {r["file_sha256"] for r in splits[s]} for s in split_names}
    pcm_hash_sets = {s: {r["pcm16k_sha256"] for r in splits[s]} for s in split_names}

    speaker_overlaps = {}
    file_overlaps = {}
    pcm_overlaps = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            pair = f"{s1}__vs__{s2}"
            speaker_overlaps[pair] = len(speaker_sets[s1] & speaker_sets[s2])
            file_overlaps[pair] = len(file_hash_sets[s1] & file_hash_sets[s2])
            pcm_overlaps[pair] = len(pcm_hash_sets[s1] & pcm_hash_sets[s2])

    assert all(v == 0 for v in speaker_overlaps.values()), f"Speaker leakage detected: {speaker_overlaps}"
    assert all(v == 0 for v in file_overlaps.values()), f"File hash leakage detected: {file_overlaps}"
    assert all(v == 0 for v in pcm_overlaps.values()), f"PCM hash leakage detected: {pcm_overlaps}"
    return {
        "speaker_overlaps": speaker_overlaps,
        "file_sha256_overlaps": file_overlaps,
        "pcm16k_sha256_overlaps": pcm_overlaps,
    }


def write_csv(path: str, rows: list[dict]):
    fieldnames = [
        "split", "dataset", "speaker_id", "raw_speaker_id", "emotion", "label_id",
        "utterance_id", "intensity", "sample_rate", "channels", "duration_sec",
        "rms", "file_sha256", "pcm16k_sha256", "audio_path",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})


def main():
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    heldout_crema = load_heldout_crema_speakers()
    print(f"Held-out CREMA-D speakers ({len(heldout_crema)}): {sorted(heldout_crema)}")

    crema_records, crema_excluded = scan_cremad(heldout_crema)
    ravdess_records, ravdess_excluded = scan_ravdess()
    splits = assign_splits(crema_records, ravdess_records, heldout_crema)
    leakage = verify_no_leakage(splits)

    all_records = []
    summary = {
        "seed": SEED,
        "emotion_to_id": EMOTION_TO_ID,
        "crema_excluded": dict(crema_excluded),
        "ravdess_excluded": dict(ravdess_excluded),
        "leakage_checks": leakage,
        "splits": {},
    }

    for split_name in ["train", "validation", "development_eval", "external_eval"]:
        rows = sorted(splits[split_name], key=lambda x: (x["dataset"], x["speaker_id"], x["utterance_id"]))
        write_csv(os.path.join(MANIFEST_DIR, f"{split_name}.csv"), rows)
        all_records.extend(rows)

        ds_counts = Counter(r["dataset"] for r in rows)
        emo_counts = Counter(r["emotion"] for r in rows)
        spk_counts = len({r["speaker_id"] for r in rows})
        durations = [r["duration_sec"] for r in rows]
        summary["splits"][split_name] = {
            "samples": len(rows),
            "speakers": spk_counts,
            "by_dataset": dict(ds_counts),
            "by_emotion": dict(emo_counts),
            "duration_min_sec": round(min(durations), 3) if durations else 0.0,
            "duration_mean_sec": round(float(np.mean(durations)), 3) if durations else 0.0,
            "duration_max_sec": round(max(durations), 3) if durations else 0.0,
        }

    write_csv(os.path.join(MANIFEST_DIR, "dataset_audit.csv"), all_records)
    with open(os.path.join(MANIFEST_DIR, "dataset_audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
