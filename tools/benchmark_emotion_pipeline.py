"""Experiment G (Phase G8): Model-only & end-to-end production pipeline latency benchmark."""

import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
OUT_DIR = ROOT / "model" / "experiment_g"

BENCH_MODELS = [
    ("Production CNN", ROOT / "model" / "emotion_model.h5"),
    ("D2: residual_cnn_l2", ROOT / "model" / "experiment_residual_cnn_l2" / "residual_cnn_l2_best.h5"),
    ("F2: joint_fer_kdef_75_25", ROOT / "model" / "experiment_f" / "joint_fer_kdef_75_25" / "best_model.h5"),
    ("F3: joint_fer_kdef_50_50", ROOT / "model" / "experiment_f" / "joint_fer_kdef_50_50" / "best_model.h5"),
]


def bench_model_only(path: Path, n_iter=200):
    t_load0 = time.perf_counter()
    m = tf.keras.models.load_model(str(path), compile=False)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    x = tf.constant(np.random.rand(1, 48, 48, 1).astype("float32"))
    for _ in range(10):
        _ = m(x, training=False)

    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        _ = m(x, training=False)
        times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times)
    mean_ms = float(np.mean(arr))
    return {
        "params": int(m.count_params()),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "load_time_ms": round(load_ms, 1),
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "std_ms": round(float(np.std(arr)), 2),
        "approx_throughput_fps": round(1000.0 / mean_ms, 1),
    }


def bench_end_to_end_pipeline(model_path: Path, sample_img_path: Path, n_iter=100):
    raw_bytes = sample_img_path.read_bytes()
    nparr = np.frombuffer(raw_bytes, np.uint8)
    haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    m = tf.keras.models.load_model(str(model_path), compile=False)
    _ = m(tf.constant(np.zeros((1, 48, 48, 1), dtype="float32")), training=False)
    emotions = ["Angry", "Happy", "Neutral", "Sad"]

    t_decode, t_detect, t_prep, t_infer, t_total = [], [], [], [], []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = haar.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=4, minSize=(30, 30))
        t2 = time.perf_counter()
        if len(faces) > 0:
            x, y, w, h = faces[0]
            roi = frame[y : y + h, x : x + w]
        else:
            roi = frame
        face = cv2.resize(roi, (48, 48))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype("float32") / 255.0
        inp = tf.constant(face.reshape(1, 48, 48, 1), dtype="float32")
        t3 = time.perf_counter()
        probs = m(inp, training=False)[0].numpy()
        best_idx = int(np.argmax(probs))
        _ = {"emotion": emotions[best_idx], "confidence": round(float(probs[best_idx]) * 100, 1)}
        t4 = time.perf_counter()

        t_decode.append((t1 - t0) * 1000.0)
        t_detect.append((t2 - t1) * 1000.0)
        t_prep.append((t3 - t2) * 1000.0)
        t_infer.append((t4 - t3) * 1000.0)
        t_total.append((t4 - t0) * 1000.0)

    return {
        "n_iter": n_iter,
        "decode_mean_ms": round(float(np.mean(t_decode)), 2),
        "haar_detect_mean_ms": round(float(np.mean(t_detect)), 2),
        "crop_preprocess_mean_ms": round(float(np.mean(t_prep)), 2),
        "inference_and_response_mean_ms": round(float(np.mean(t_infer)), 2),
        "total_pipeline_mean_ms": round(float(np.mean(t_total)), 2),
        "total_pipeline_p95_ms": round(float(np.percentile(t_total, 95)), 2),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env_info = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "tensorflow": tf.__version__,
        "opencv": cv2.__version__,
        "intra_op_threads": tf.config.threading.get_intra_op_parallelism_threads(),
        "inter_op_threads": tf.config.threading.get_inter_op_parallelism_threads(),
        "gpus": [str(g) for g in tf.config.list_physical_devices("GPU")],
        "batch_size": 1,
        "warmup_iters": 10,
        "benchmark_iters": 200,
    }
    model_results = []
    for name, path in BENCH_MODELS:
        res = bench_model_only(path)
        res["model"] = name
        model_results.append(res)
        print(f"Model-only {name}: mean={res['mean_ms']} ms, p50={res['median_ms']} ms, p95={res['p95_ms']} ms, p99={res['p99_ms']} ms")

    (OUT_DIR / "latency_benchmark.json").write_text(
        json.dumps({"environment": env_info, "models": model_results}, indent=2),
        encoding="utf-8",
    )

    sample_img = next((ROOT / "dataset" / "kdef_clean" / "test" / "happy").glob("*.JPG"))
    e2e = bench_end_to_end_pipeline(ROOT / "model" / "experiment_f" / "joint_fer_kdef_75_25" / "best_model.h5", sample_img)
    print("End-to-end pipeline (F2):", e2e)
    (OUT_DIR / "production_pipeline_benchmark.json").write_text(
        json.dumps({"environment": env_info, "model": "F2: joint_fer_kdef_75_25", "pipeline": e2e}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
