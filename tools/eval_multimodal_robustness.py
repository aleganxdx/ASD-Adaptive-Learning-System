import csv
import json
import math
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import soundfile as sf
import tensorflow as tf
import torch
from scipy.signal import resample_poly
from sklearn.metrics import accuracy_score, f1_score
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from multimodal import canonical_unavailable, fuse_canonical_emotions
from extract_multimodal_predictions import compute_facial_quality, compute_vocal_quality

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]
EMO_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}
F2_PATH = os.path.join(PROJECT_ROOT, "model", "experiment_f", "joint_fer_kdef_75_25", "best_model.h5")
H3_DIR = os.path.join(PROJECT_ROOT, "model", "experiment_h", "h3_wav2vec2_joint_crema_ravdess")
MANIFEST = os.path.join(PROJECT_ROOT, "dataset", "multimodal", "manifests", "development_eval_pairs.csv")
FUSION_CFG = os.path.join(PROJECT_ROOT, "model", "experiment_i", "fusion_config.json")
OUT_JSON = os.path.join(PROJECT_ROOT, "model", "experiment_i", "robustness_results.json")
SEED = 20261127


def infer_face_degraded(vid_abs: str, f2_model, cascade, mode: str, rng: np.random.Generator) -> dict:
    if mode == "face_removed":
        return canonical_unavailable("f2", "face_removed", 1000.0)
    if mode == "face_exception":
        return canonical_unavailable("f2", "inference_exception", 1000.0)

    cap = cv2.VideoCapture(vid_abs)
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(round(vid_fps / 5.0)))
    sampled, detected = 0, 0
    frame_probs, bboxes, sharps, brights = [], [], [], []
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if f_idx % step == 0:
            sampled += 1
            if mode == "face_intermittent" and (sampled % 2 == 0):
                f_idx += 1
                continue
            if mode == "face_blur":
                frame = cv2.GaussianBlur(frame, (15, 15), 4.0)
            elif mode == "face_low_bright":
                frame = np.clip(frame.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
            elif mode == "face_occlusion":
                h_i, w_i = frame.shape[:2]
                frame[h_i // 2 :, w_i // 4 : 3 * w_i // 4] = 0

            h_i, w_i = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=4, minSize=(30, 30))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                roi = frame[y : y + h, x : x + w]
                if roi.size > 0:
                    detected += 1
                    bboxes.append((w * h) / float(h_i * w_i))
                    rgray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    sharps.append(float(cv2.Laplacian(rgray, cv2.CV_64F).var()))
                    brights.append(float(np.mean(rgray) / 255.0))
                    inp = tf.constant((cv2.resize(rgray, (48, 48)).astype("float32") / 255.0).reshape(1, 48, 48, 1))
                    p = np.maximum(f2_model(inp, training=False)[0].numpy().astype(np.float64), 0.0)
                    if np.sum(p) > 0:
                        frame_probs.append(p / np.sum(p))
        f_idx += 1
    cap.release()

    if not frame_probs:
        return canonical_unavailable("f2", "no_face_detected", 1000.0)
    cov = detected / float(sampled) if sampled > 0 else 0.0
    mp = np.mean(np.vstack(frame_probs), axis=0)
    mp = mp / np.sum(mp)
    q = compute_facial_quality(cov, bboxes, sharps, brights, frame_probs)
    ts = 900.0 if mode == "face_stale" else 1000.0
    return {
        "probabilities": {EMOTIONS[i]: float(mp[i]) for i in range(4)},
        "predicted_emotion": EMOTIONS[int(np.argmax(mp))],
        "confidence": float(np.max(mp)),
        "available": True,
        "signal_quality": q,
        "timestamp": ts,
        "model_id": "f2",
        "is_fallback": False,
    }


def infer_voice_degraded(aud_abs: str, h3_model, h3_fe, h3_device, mode: str, rng: np.random.Generator) -> dict:
    if mode == "voice_removed":
        return canonical_unavailable("h3", "voice_removed", 1000.0)
    if mode == "voice_invalid_probs":
        return {
            "probabilities": {"Angry": float("nan"), "Happy": 0.2, "Neutral": 0.2, "Sad": 0.2},
            "predicted_emotion": "Happy",
            "confidence": 0.2,
            "available": True,
            "signal_quality": 1.0,
            "timestamp": 1000.0,
            "model_id": "h3",
            "is_fallback": False,
        }

    data, sr = sf.read(aud_abs, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != 16000:
        g = math.gcd(16000, int(sr))
        data = resample_poly(data.astype(np.float32), 16000 // g, int(sr) // g).astype(np.float32)

    if mode == "voice_silent":
        data = np.zeros_like(data)
    elif mode == "voice_low_gain":
        data = data * 0.15
    elif mode == "voice_truncate":
        data = data[: int(0.6 * 16000)]
    elif mode == "voice_noise":
        rms = float(np.sqrt(np.mean(np.square(data)))) + 1e-8
        noise_std = rms / (10.0 ** (10.0 / 20.0))  # 10 dB SNR moderate noise
        data = np.clip(data + rng.normal(0.0, noise_std, size=data.shape).astype(np.float32), -1.0, 1.0)

    q, _, _ = compute_vocal_quality(data)
    if len(data) < int(0.2 * 16000) or q <= 0.0:
        return canonical_unavailable("h3", "silent_or_short", 1000.0)

    inp = h3_fe(data, sampling_rate=16000, return_tensors="pt", padding=True)
    inp = {k: v.to(h3_device) for k, v in inp.items()}
    with torch.no_grad():
        logits = h3_model(**inp).logits[0].detach().cpu()
    probs = torch.softmax(logits, dim=-1).numpy().astype(np.float64)
    probs = probs / np.sum(probs)
    ts = 900.0 if mode == "voice_stale" else 1000.0
    return {
        "probabilities": {EMOTIONS[i]: float(probs[i]) for i in range(4)},
        "predicted_emotion": EMOTIONS[int(np.argmax(probs))],
        "confidence": float(np.max(probs)),
        "available": True,
        "signal_quality": q,
        "timestamp": ts,
        "model_id": "h3",
        "is_fallback": False,
    }


def main():
    rng = np.random.default_rng(SEED)
    with open(MANIFEST, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    idxs = sorted(rng.choice(len(all_rows), size=min(90, len(all_rows)), replace=False))
    rows = [all_rows[i] for i in idxs]

    rel_weights = {"face": 0.6, "voice": 0.8}
    best_w = 0.3
    if os.path.exists(FUSION_CFG):
        cfg = json.load(open(FUSION_CFG, encoding="utf-8"))
        rel_weights = cfg.get("reliability_weights", rel_weights)
        best_w = cfg.get("best_static_face_weight", best_w)

    f2_model = tf.keras.models.load_model(F2_PATH)
    _ = f2_model(tf.constant(np.zeros((1, 48, 48, 1), dtype="float32")), training=False)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    h3_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h3_fe = Wav2Vec2FeatureExtractor.from_pretrained(H3_DIR, local_files_only=True)
    h3_model = Wav2Vec2ForSequenceClassification.from_pretrained(H3_DIR, local_files_only=True).to(h3_device)
    h3_model.eval()

    scenarios = [
        ("clean_baseline", "clean", "clean"),
        ("face_blur", "face_blur", "clean"),
        ("face_low_bright", "face_low_bright", "clean"),
        ("face_occlusion", "face_occlusion", "clean"),
        ("face_intermittent", "face_intermittent", "clean"),
        ("face_removed", "face_removed", "clean"),
        ("voice_noise_10db", "clean", "voice_noise"),
        ("voice_low_gain", "clean", "voice_low_gain"),
        ("voice_truncate_0.6s", "clean", "voice_truncate"),
        ("voice_silent", "clean", "voice_silent"),
        ("voice_removed", "clean", "voice_removed"),
        ("face_stale", "face_stale", "clean"),
        ("voice_stale", "clean", "voice_stale"),
        ("voice_invalid_probs", "clean", "voice_invalid_probs"),
        ("face_exception", "face_exception", "clean"),
        ("both_unavailable", "face_removed", "voice_removed"),
    ]

    strategies = ["equal_weight", "confidence_weighted", "quality_reliability", "static_weighted"]
    report = {"subset_size": len(rows), "synthetic_perturbation_note": "Signal-level perturbations applied to 90 CREMA-D dev_eval clips", "scenarios": {}}

    for sc_name, f_mode, v_mode in scenarios:
        t0 = time.perf_counter()
        obs_pairs = []
        for r in rows:
            f_obs = infer_face_degraded(os.path.join(PROJECT_ROOT, r["video_path"]), f2_model, cascade, f_mode, rng)
            v_obs = infer_voice_degraded(os.path.join(PROJECT_ROOT, r["audio_path"]), h3_model, h3_fe, h3_device, v_mode, rng)
            obs_pairs.append((EMO_TO_ID[r["ground_truth_emotion"]], f_obs, v_obs))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        sc_out = {"elapsed_sec": round(elapsed_ms / 1000.0, 2), "strategies": {}}
        for strat in strategies:
            yt, yp, invalid_cnt = [], [], 0
            for gt, f_obs, v_obs in obs_pairs:
                res = fuse_canonical_emotions(
                    f_obs, v_obs, strategy=strat, static_face_weight=best_w, reliability_weights=rel_weights, max_age_sec=15.0, now_ts=1000.0
                )
                if res["available"] and res["predicted_emotion"] in EMO_TO_ID:
                    probs = list(res["probabilities"].values())
                    if not all(math.isfinite(p) and p >= 0.0 for p in probs):
                        invalid_cnt += 1
                    yt.append(gt)
                    yp.append(EMO_TO_ID[res["predicted_emotion"]])
            cov = len(yt) / float(len(obs_pairs))
            acc = round(float(accuracy_score(yt, yp)), 4) if yt else 0.0
            mf1 = round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4) if yt else 0.0
            sc_out["strategies"][strat] = {"accuracy": acc, "macro_f1": mf1, "coverage": round(cov, 4), "invalid_outputs": invalid_cnt}
        report["scenarios"][sc_name] = sc_out
        print(f"[Robustness] {sc_name}: {sc_out['strategies']['quality_reliability']}", flush=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved robustness results to", OUT_JSON)


if __name__ == "__main__":
    main()
