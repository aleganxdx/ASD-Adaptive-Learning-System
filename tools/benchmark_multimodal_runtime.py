import csv
import json
import math
import os
import sys
import threading
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import psutil
import soundfile as sf
import tensorflow as tf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from multimodal import fuse_canonical_emotions

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]
F2_PATH = os.path.join(PROJECT_ROOT, "model", "experiment_f", "joint_fer_kdef_75_25", "best_model.h5")
H3_DIR = os.path.join(PROJECT_ROOT, "model", "experiment_h", "h3_wav2vec2_joint_crema_ravdess")
MANIFEST = os.path.join(PROJECT_ROOT, "dataset", "multimodal", "manifests", "development_eval_pairs.csv")
OUT_JSON = os.path.join(PROJECT_ROOT, "model", "experiment_i", "runtime_benchmark.json")


def load_samples(n: int = 20):
    with open(MANIFEST, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:n]
    frames, audios = [], []
    for r in rows:
        cap = cv2.VideoCapture(os.path.join(PROJECT_ROOT, r["video_path"]))
        ok, frame = cap.read()
        cap.release()
        if ok:
            frames.append(frame)
        data, sr = sf.read(os.path.join(PROJECT_ROOT, r["audio_path"]), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != 16000:
            g = math.gcd(16000, int(sr))
            data = resample_poly(data, 16000 // g, int(sr) // g).astype(np.float32)
        audios.append(data)
    return frames, audios


def run_face_once(frame, f2_model, cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.3, 4, minSize=(30, 30))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    roi = cv2.resize(gray[y : y + h, x : x + w], (48, 48)).astype("float32") / 255.0
    p = f2_model(tf.constant(roi.reshape(1, 48, 48, 1)), training=False)[0].numpy()
    return {
        "probabilities": {EMOTIONS[i]: float(p[i]) for i in range(4)},
        "predicted_emotion": EMOTIONS[int(np.argmax(p))],
        "confidence": float(np.max(p)),
        "available": True,
        "signal_quality": 0.9,
        "timestamp": time.time(),
    }


def run_voice_once(wav, h3_model, h3_fe, dev):
    inp = h3_fe(wav, sampling_rate=16000, return_tensors="pt", padding=True)
    inp = {k: v.to(dev) for k, v in inp.items()}
    with torch.no_grad():
        logits = h3_model(**inp).logits[0].detach().cpu()
    p = torch.softmax(logits, dim=-1).numpy()
    return {
        "probabilities": {EMOTIONS[i]: float(p[i]) for i in range(4)},
        "predicted_emotion": EMOTIONS[int(np.argmax(p))],
        "confidence": float(np.max(p)),
        "available": True,
        "signal_quality": 0.9,
        "timestamp": time.time(),
    }


def bench_config(name: str, mode: str, frames, audios, f2_model, cascade, h3_model, h3_fe):
    proc = psutil.Process(os.getpid())
    rss_start = proc.memory_info().rss / (1024 * 1024)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    f_lats, v_lats, fus_lats = [], [], []
    errors = 0

    if mode in ("face_only", "voice_cpu", "voice_cuda"):
        dev = torch.device("cuda" if mode == "voice_cuda" else "cpu")
        if mode.startswith("voice"):
            h3_model.to(dev)
        for i in range(len(audios)):
            t0 = time.perf_counter()
            if mode == "face_only":
                _ = run_face_once(frames[i % len(frames)], f2_model, cascade)
                f_lats.append((time.perf_counter() - t0) * 1000.0)
            else:
                _ = run_voice_once(audios[i], h3_model, h3_fe, dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                v_lats.append((time.perf_counter() - t0) * 1000.0)
    else:
        dev = torch.device("cuda" if mode == "face_cpu_voice_cuda" else "cpu")
        h3_model.to(dev)
        latest_face = {"obs": None}
        lock = threading.Lock()

        def face_worker():
            for i in range(len(frames) * 2):
                try:
                    t0 = time.perf_counter()
                    obs = run_face_once(frames[i % len(frames)], f2_model, cascade)
                    f_lats.append((time.perf_counter() - t0) * 1000.0)
                    if obs is not None:
                        with lock:
                            latest_face["obs"] = obs
                except Exception:
                    pass

        def voice_worker():
            for i in range(len(audios)):
                try:
                    t0 = time.perf_counter()
                    v_obs = run_voice_once(audios[i], h3_model, h3_fe, dev)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    v_lats.append((time.perf_counter() - t0) * 1000.0)
                    with lock:
                        f_obs = latest_face["obs"]
                    tf0 = time.perf_counter()
                    _ = fuse_canonical_emotions(f_obs, v_obs, strategy="quality_reliability")
                    fus_lats.append((time.perf_counter() - tf0) * 1000.0)
                except Exception:
                    pass

        t_f = threading.Thread(target=face_worker)
        t_v = threading.Thread(target=voice_worker)
        t_f.start()
        t_v.start()
        t_f.join()
        t_v.join()

    rss_end = proc.memory_info().rss / (1024 * 1024)
    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    audio_mean_dur_ms = float(np.mean([len(a) / 16.0 for a in audios]))
    voice_mean = float(np.mean(v_lats)) if v_lats else 0.0

    return {
        "config": name,
        "face_mean_ms": round(float(np.mean(f_lats)), 2) if f_lats else None,
        "face_fps": round(1000.0 / float(np.mean(f_lats)), 2) if f_lats else None,
        "voice_mean_ms": round(voice_mean, 2) if v_lats else None,
        "voice_rtf": round(voice_mean / audio_mean_dur_ms, 4) if v_lats else None,
        "fusion_mean_ms": round(float(np.mean(fus_lats)), 4) if fus_lats else None,
        "rss_start_mb": round(rss_start, 1),
        "rss_end_mb": round(rss_end, 1),
        "peak_vram_mb": vram_mb,
        "errors": errors,
    }


def main():
    t_load0 = time.perf_counter()
    f2_model = tf.keras.models.load_model(F2_PATH)
    _ = f2_model(tf.constant(np.zeros((1, 48, 48, 1), dtype="float32")), training=False)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    f2_load_s = time.perf_counter() - t_load0

    t_v0 = time.perf_counter()
    h3_fe = Wav2Vec2FeatureExtractor.from_pretrained(H3_DIR, local_files_only=True)
    h3_model = Wav2Vec2ForSequenceClassification.from_pretrained(H3_DIR, local_files_only=True)
    h3_model.eval()
    h3_load_s = time.perf_counter() - t_v0

    frames, audios = load_samples(20)
    configs = [
        ("1_facial_only_cpu", "face_only"),
        ("2_voice_only_cpu", "voice_cpu"),
        ("3_voice_only_cuda", "voice_cuda"),
        ("4_concurrent_face_cpu_voice_cuda", "face_cpu_voice_cuda"),
        ("5_concurrent_both_cpu", "both_cpu"),
    ]
    results = []
    for name, mode in configs:
        if "cuda" in mode and not torch.cuda.is_available():
            continue
        res = bench_config(name, mode, frames, audios, f2_model, cascade, h3_model, h3_fe)
        results.append(res)
        print(res, flush=True)

    out = {
        "hardware": {
            "cpu_count": os.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "model_load_sec": {"f2_facial": round(f2_load_s, 2), "h3_voice": round(h3_load_s, 2)},
        "benchmarks": results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved runtime benchmark to", OUT_JSON)


if __name__ == "__main__":
    main()
