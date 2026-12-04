import argparse
import json
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EMOTIONS = ["angry", "happy", "neutral", "sad"]


def get_dir_size_mb(path: str) -> float:
    if not os.path.isdir(path):
        return 0.0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return round(total / (1024 * 1024), 2)


def benchmark_model(name: str, model_path: str, wav_paths: list[str], device_str: str, warmup: int = 3):
    from huggingface_hub import snapshot_download
    resolved_path = model_path if os.path.isdir(model_path) else snapshot_download(model_path, local_files_only=True)
    device = torch.device(device_str)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(resolved_path, local_files_only=True)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(resolved_path, local_files_only=True).to(device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())

    # Preload waveforms for model-only benchmark
    preloaded = []
    for p in wav_paths:
        data, sr = sf.read(p, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != 16000:
            data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        preloaded.append(fe(data, sampling_rate=16000, return_tensors="pt", padding=True))

    for inp in preloaded[:warmup]:
        d_inp = {k: v.to(device) for k, v in inp.items()}
        with torch.no_grad():
            _ = model(**d_inp).logits
        if device.type == "cuda":
            torch.cuda.synchronize()

    model_only_ms = []
    for inp in preloaded:
        d_inp = {k: v.to(device) for k, v in inp.items()}
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(**d_inp).logits
        if device.type == "cuda":
            torch.cuda.synchronize()
        model_only_ms.append((time.perf_counter() - t0) * 1000.0)

    e2e_ms = []
    for p in wav_paths:
        t0 = time.perf_counter()
        data, sr = sf.read(p, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != 16000:
            data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        inp = fe(data, sampling_rate=16000, return_tensors="pt", padding=True)
        d_inp = {k: v.to(device) for k, v in inp.items()}
        with torch.no_grad():
            _ = model(**d_inp).logits
        if device.type == "cuda":
            torch.cuda.synchronize()
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model": name,
        "device": device_str,
        "samples": len(wav_paths),
        "total_params": total_params,
        "disk_size_mb": get_dir_size_mb(model_path),
        "model_only_mean_ms": round(float(np.mean(model_only_ms)), 2),
        "model_only_p95_ms": round(float(np.percentile(model_only_ms, 95)), 2),
        "e2e_mean_ms": round(float(np.mean(e2e_ms)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 2),
    }


def main():
    import csv

    manifest = os.path.join(PROJECT_ROOT, "dataset", "voice", "manifests", "development_eval.csv")
    with open(manifest, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:30]
    wav_paths = [os.path.join(PROJECT_ROOT, r["audio_path"]) for r in rows]

    candidates = [("baseline_superb", "superb/wav2vec2-base-superb-er")]
    for exp_dir in [
        "h1_wav2vec2_crema_frozen",
        "h2_wav2vec2_crema_partial_ft",
        "h3_wav2vec2_joint_crema_ravdess",
    ]:
        p = os.path.join(PROJECT_ROOT, "model", "experiment_h", exp_dir)
        if os.path.isdir(p):
            candidates.append((exp_dir, p))

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    results = []
    for name, path in candidates:
        for dev in devices:
            results.append(benchmark_model(name, path, wav_paths, dev))

    out_dir = os.path.join(PROJECT_ROOT, "model", "experiment_h")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "latency_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
