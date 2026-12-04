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
from multimodal import EngagementTemporalSmoother, engagement_score, estimate_engagement_canonical, fuse_canonical_emotions

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]
F2_PATH = os.path.join(PROJECT_ROOT, "model", "experiment_f", "joint_fer_kdef_75_25", "best_model.h5")
H3_DIR = os.path.join(PROJECT_ROOT, "model", "experiment_h", "h3_wav2vec2_joint_crema_ravdess")
MANIFEST = os.path.join(PROJECT_ROOT, "dataset", "multimodal", "manifests", "development_eval_pairs.csv")
OUT_JSON = os.path.join(PROJECT_ROOT, "model", "experiment_j", "runtime_benchmark.json")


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


def bench_mode(mode: str, frames, audios, f2_model, cascade, h3_model, h3_fe, dev):
    proc = psutil.Process(os.getpid())
    rss_start = proc.memory_info().rss / (1024 * 1024)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    f_lats, v_lats, eng_lats = [], [], []
    smoother = EngagementTemporalSmoother(method="ema", alpha=0.35, window_size=5)
    latest_face = {"emo": "Neutral", "conf": 0.0, "avail": False}
    lock = threading.Lock()

    def face_worker():
        for i in range(len(frames) * 2):
            t0 = time.perf_counter()
            gray = cv2.cvtColor(frames[i % len(frames)], cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.3, 4, minSize=(30, 30))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                roi = cv2.resize(gray[y : y + h, x : x + w], (48, 48)).astype("float32") / 255.0
                p = f2_model(tf.constant(roi.reshape(1, 48, 48, 1)), training=False)[0].numpy()
                with lock:
                    latest_face["emo"] = EMOTIONS[int(np.argmax(p))]
                    latest_face["conf"] = float(np.max(p))
                    latest_face["avail"] = True
            f_lats.append((time.perf_counter() - t0) * 1000.0)

    def voice_worker():
        for i in range(len(audios)):
            t0 = time.perf_counter()
            inp = h3_fe(audios[i], sampling_rate=16000, return_tensors="pt", padding=True)
            inp = {k: v.to(dev) for k, v in inp.items()}
            with torch.no_grad():
                logits = h3_model(**inp).logits[0].detach().cpu()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            p = torch.softmax(logits, dim=-1).numpy()
            v_emo = EMOTIONS[int(np.argmax(p))]
            v_conf = float(np.max(p))
            v_lats.append((time.perf_counter() - t0) * 1000.0)

            te0 = time.perf_counter()
            with lock:
                fe, fc, fa = latest_face["emo"], latest_face["conf"], latest_face["avail"]
            if mode == "heuristic":
                _ = engagement_score(
                    face_emotion=fe, face_confidence=fc,
                    voice_emotion=v_emo, voice_confidence=v_conf,
                    task_accuracy=80.0, interaction_score=100.0,
                )
            elif mode == "canonical_non_penalizing":
                res = estimate_engagement_canonical(
                    face_available=fa, face_emotion=fe, face_confidence=fc,
                    voice_available=True, voice_emotion=v_emo, voice_confidence=v_conf,
                    task_accuracy=80.0, interaction_score=100.0,
                )
                _ = smoother.update(res["engagement_score"], "bench")
            eng_lats.append((time.perf_counter() - te0) * 1000.0)

    t_f = threading.Thread(target=face_worker)
    t_v = threading.Thread(target=voice_worker)
    t_f.start()
    t_v.start()
    t_f.join()
    t_v.join()

    rss_end = proc.memory_info().rss / (1024 * 1024)
    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    return {
        "mode": mode,
        "face_mean_ms": round(float(np.mean(f_lats)), 2),
        "face_fps": round(1000.0 / float(np.mean(f_lats)), 2),
        "voice_mean_ms": round(float(np.mean(v_lats)), 2),
        "engagement_mean_ms": round(float(np.mean(eng_lats)), 4),
        "rss_start_mb": round(rss_start, 1),
        "rss_end_mb": round(rss_end, 1),
        "peak_vram_mb": vram_mb,
    }


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    f2_model = tf.keras.models.load_model(F2_PATH)
    _ = f2_model(tf.constant(np.zeros((1, 48, 48, 1), dtype="float32")), training=False)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h3_fe = Wav2Vec2FeatureExtractor.from_pretrained(H3_DIR, local_files_only=True)
    h3_model = Wav2Vec2ForSequenceClassification.from_pretrained(H3_DIR, local_files_only=True).to(dev)
    h3_model.eval()

    frames, audios = load_samples(20)
    results = [
        bench_mode(m, frames, audios, f2_model, cascade, h3_model, h3_fe, dev)
        for m in ("heuristic", "canonical_non_penalizing", "disabled")
    ]
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"device_voice": str(dev), "results": results}, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
