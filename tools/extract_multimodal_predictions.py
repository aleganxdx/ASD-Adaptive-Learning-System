import csv
import hashlib
import json
import math
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import soundfile as sf
import tensorflow as tf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]
F2_PATH = os.path.join(PROJECT_ROOT, "model", "experiment_f", "joint_fer_kdef_75_25", "best_model.h5")
H3_DIR = os.path.join(PROJECT_ROOT, "model", "experiment_h", "h3_wav2vec2_joint_crema_ravdess")
MANIFEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "multimodal", "manifests")
OUT_DIR = os.path.join(PROJECT_ROOT, "model", "experiment_i")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_facial_quality(coverage: float, bbox_ratios: list[float], sharpnesses: list[float], brightnesses: list[float], frame_probs: list[np.ndarray]) -> float:
    if coverage <= 0.0 or not frame_probs:
        return 0.0
    cov_s = min(1.0, coverage / 0.8)
    mean_bbox = float(np.mean(bbox_ratios)) if bbox_ratios else 0.0
    bbox_s = min(1.0, mean_bbox / 0.08)
    mean_sharp = float(np.mean(sharpnesses)) if sharpnesses else 0.0
    sharp_s = min(1.0, mean_sharp / 100.0)
    mean_bright = float(np.mean(brightnesses)) if brightnesses else 0.5
    illum_s = max(0.0, 1.0 - abs(mean_bright - 0.5) * 2.0)
    if len(frame_probs) > 1:
        prob_std = float(np.mean(np.std(np.vstack(frame_probs), axis=0)))
        cons_s = max(0.0, 1.0 - 2.0 * prob_std)
    else:
        cons_s = 0.7
    q = 0.40 * cov_s + 0.20 * bbox_s + 0.15 * sharp_s + 0.10 * illum_s + 0.15 * cons_s
    return round(max(0.0, min(1.0, q)), 4)


def compute_vocal_quality(data_16k: np.ndarray) -> tuple[float, float, float]:
    if len(data_16k) == 0:
        return 0.0, 1.0, 0.0
    dur = len(data_16k) / 16000.0
    rms = float(np.sqrt(np.mean(np.square(data_16k))))
    silence_frac = float(np.mean(np.abs(data_16k) < 0.005))
    clip_frac = float(np.mean(np.abs(data_16k) >= 0.99))
    if dur < 0.2 or rms < 1e-4:
        return 0.0, silence_frac, clip_frac
    dur_s = min(1.0, dur / 1.5)
    act_s = max(0.0, 1.0 - silence_frac)
    clip_pen = max(0.0, 1.0 - 5.0 * clip_frac)
    q = dur_s * (0.5 + 0.5 * act_s) * clip_pen
    return round(max(0.0, min(1.0, q)), 4), round(silence_frac, 4), round(clip_frac, 4)


def extract_split(split_name: str, manifest_csv: str, f2_model, cascade, h3_model, h3_fe, h3_device, target_fps: float = 5.0):
    with open(manifest_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    for idx, r in enumerate(rows, 1):
        vid_abs = os.path.join(PROJECT_ROOT, r["video_path"])
        aud_abs = os.path.join(PROJECT_ROOT, r["audio_path"])

        # ── Facial extraction (F2, 5 fps) ──
        t_f0 = time.perf_counter()
        cap = cv2.VideoCapture(vid_abs)
        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        step = max(1, int(round(vid_fps / target_fps)))
        sampled_frames = 0
        detected_frames = 0
        frame_probs = []
        bbox_ratios = []
        sharpnesses = []
        brightnesses = []

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                sampled_frames += 1
                h_img, w_img = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=4, minSize=(30, 30))
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                    roi = frame[y : y + h, x : x + w]
                    if roi.size > 0:
                        detected_frames += 1
                        bbox_ratios.append((w * h) / float(h_img * w_img))
                        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        sharpnesses.append(float(cv2.Laplacian(roi_gray, cv2.CV_64F).var()))
                        brightnesses.append(float(np.mean(roi_gray) / 255.0))
                        face_48 = cv2.resize(roi_gray, (48, 48)).astype("float32") / 255.0
                        inp = tf.constant(face_48.reshape(1, 48, 48, 1), dtype=tf.float32)
                        probs = f2_model(inp, training=False)[0].numpy().astype(np.float64)
                        probs = np.maximum(probs, 0.0)
                        s = float(np.sum(probs))
                        if s > 0:
                            frame_probs.append(probs / s)
            frame_idx += 1
        cap.release()
        face_lat_ms = (time.perf_counter() - t_f0) * 1000.0

        face_cov = detected_frames / float(sampled_frames) if sampled_frames > 0 else 0.0
        if frame_probs:
            clip_face_probs = np.mean(np.vstack(frame_probs), axis=0)
            clip_face_probs = clip_face_probs / float(np.sum(clip_face_probs))
            face_avail = True
            face_pred = EMOTIONS[int(np.argmax(clip_face_probs))]
            face_conf = float(np.max(clip_face_probs))
            face_var = float(np.mean(np.std(np.vstack(frame_probs), axis=0))) if len(frame_probs) > 1 else 0.0
            face_qual = compute_facial_quality(face_cov, bbox_ratios, sharpnesses, brightnesses, frame_probs)
        else:
            clip_face_probs = np.zeros(4, dtype=np.float64)
            face_avail = False
            face_pred = ""
            face_conf = 0.0
            face_var = 0.0
            face_qual = 0.0

        # ── Vocal extraction (H3, 16kHz mono float32) ──
        t_v0 = time.perf_counter()
        data, sr = sf.read(aud_abs, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != 16000:
            g = math.gcd(16000, int(sr))
            data_16k = resample_poly(data.astype(np.float32), 16000 // g, int(sr) // g).astype(np.float32)
        else:
            data_16k = data.astype(np.float32)

        voice_qual, silence_frac, clip_frac = compute_vocal_quality(data_16k)
        if len(data_16k) >= int(0.2 * 16000) and voice_qual > 0.0:
            inputs = h3_fe(data_16k, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(h3_device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = h3_model(**inputs).logits[0].detach().cpu()
            v_probs = torch.softmax(logits, dim=-1).numpy().astype(np.float64)
            # H3 config.id2label is already {0:'angry', 1:'happy', 2:'neutral', 3:'sad'}
            v_probs = v_probs / float(np.sum(v_probs))
            voice_avail = True
            voice_pred = EMOTIONS[int(np.argmax(v_probs))]
            voice_conf = float(np.max(v_probs))
            voice_logits = logits.numpy().astype(np.float64)
        else:
            v_probs = np.zeros(4, dtype=np.float64)
            voice_logits = np.zeros(4, dtype=np.float64)
            voice_avail = False
            voice_pred = ""
            voice_conf = 0.0
        voice_lat_ms = (time.perf_counter() - t_v0) * 1000.0

        results.append({
            "recording_id": r["recording_id"],
            "speaker_id": r["speaker_id"],
            "ground_truth_emotion": r["ground_truth_emotion"],
            "intensity": r["intensity"],
            "sampled_frames": sampled_frames,
            "detected_frames": detected_frames,
            "face_detection_coverage": round(face_cov, 4),
            "face_available": face_avail,
            "face_pred": face_pred,
            "face_confidence": round(face_conf, 6),
            "face_variability": round(face_var, 6),
            "face_signal_quality": face_qual,
            "face_prob_Angry": round(float(clip_face_probs[0]), 6),
            "face_prob_Happy": round(float(clip_face_probs[1]), 6),
            "face_prob_Neutral": round(float(clip_face_probs[2]), 6),
            "face_prob_Sad": round(float(clip_face_probs[3]), 6),
            "face_latency_ms": round(face_lat_ms, 2),
            "audio_duration_sec": r["audio_duration_sec"],
            "voice_available": voice_avail,
            "voice_pred": voice_pred,
            "voice_confidence": round(voice_conf, 6),
            "voice_signal_quality": voice_qual,
            "voice_silence_frac": silence_frac,
            "voice_clip_frac": clip_frac,
            "voice_prob_Angry": round(float(v_probs[0]), 6),
            "voice_prob_Happy": round(float(v_probs[1]), 6),
            "voice_prob_Neutral": round(float(v_probs[2]), 6),
            "voice_prob_Sad": round(float(v_probs[3]), 6),
            "voice_logit_Angry": round(float(voice_logits[0]), 6),
            "voice_logit_Happy": round(float(voice_logits[1]), 6),
            "voice_logit_Neutral": round(float(voice_logits[2]), 6),
            "voice_logit_Sad": round(float(voice_logits[3]), 6),
            "voice_latency_ms": round(voice_lat_ms, 2),
        })

        if idx % 200 == 0 or idx == len(rows):
            print(f"[{split_name}] {idx}/{len(rows)} extracted", flush=True)

    return results


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    f2_model = tf.keras.models.load_model(F2_PATH)
    _ = f2_model(tf.constant(np.zeros((1, 48, 48, 1), dtype="float32")), training=False)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    h3_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h3_fe = Wav2Vec2FeatureExtractor.from_pretrained(H3_DIR, local_files_only=True)
    h3_model = Wav2Vec2ForSequenceClassification.from_pretrained(H3_DIR, local_files_only=True).to(h3_device)
    h3_model.eval()

    ckpt_manifest = {
        "facial_checkpoint": {
            "id": "f2_joint_fer_kdef_75_25",
            "path": os.path.relpath(F2_PATH, PROJECT_ROOT).replace("\\", "/"),
            "sha256": sha256_file(F2_PATH),
            "preprocessing": "48x48 grayscale /255.0, Haar cascade (1.3, 4, (30,30)), 5 fps clip mean",
        },
        "voice_checkpoint": {
            "id": "h3_wav2vec2_joint_crema_ravdess",
            "path": os.path.relpath(H3_DIR, PROJECT_ROOT).replace("\\", "/"),
            "weights_sha256": sha256_file(os.path.join(H3_DIR, "model.safetensors")),
            "device": str(h3_device),
            "preprocessing": "mono 16kHz float32 resample_poly + Wav2Vec2FeatureExtractor",
        },
        "canonical_emotions": EMOTIONS,
    }
    with open(os.path.join(OUT_DIR, "checkpoint_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(ckpt_manifest, f, indent=2)

    for split_name, csv_name, out_name in [
        ("validation", "validation_pairs.csv", "validation_predictions.csv"),
        ("development_eval", "development_eval_pairs.csv", "development_eval_predictions.csv"),
    ]:
        rows = extract_split(
            split_name, os.path.join(MANIFEST_DIR, csv_name), f2_model, cascade, h3_model, h3_fe, h3_device
        )
        out_csv = os.path.join(OUT_DIR, out_name)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved {len(rows)} rows -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
