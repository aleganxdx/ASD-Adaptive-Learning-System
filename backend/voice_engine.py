"""
voice_engine.py — Wav2Vec2 Voice Emotion Analysis Engine
=========================================================
Encapsulates Wav2Vec2 audio loading, preprocessing, and prediction.
Supports configurable VOICE_MODEL_PATH and VOICE_DEVICE (auto/cpu/cuda)
without modifying production defaults, plus canonical 4-class probability output.
"""

import os
import time
import numpy as np

CANONICAL_EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]
_LABEL_TO_CANONICAL = {
    "neu": "Neutral",
    "neutral": "Neutral",
    "ang": "Angry",
    "angry": "Angry",
    "anger": "Angry",
    "hap": "Happy",
    "happy": "Happy",
    "happiness": "Happy",
    "sad": "Sad",
    "sadness": "Sad",
}

# Cache loaded model/feature_extractor/device per configuration key
_loaded_bundle = None
_loaded_key = None


def _get_voice_settings():
    try:
        from config import ENABLE_REAL_WAV2VEC2, VOICE_MODEL_PATH, VOICE_DEVICE
        return bool(ENABLE_REAL_WAV2VEC2), VOICE_MODEL_PATH, VOICE_DEVICE
    except Exception:
        return (
            os.environ.get("ENABLE_REAL_WAV2VEC2", "true").lower() in ("1", "true", "yes"),
            os.environ.get("VOICE_MODEL_PATH", "superb/wav2vec2-base-superb-er"),
            os.environ.get("VOICE_DEVICE", "auto"),
        )


def resolve_voice_device(device_pref="auto"):
    import torch

    pref = (device_pref or "auto").strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[WARNING] VOICE_DEVICE=cuda requested, but CUDA is unavailable; falling back to cpu.")
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def reset_voice_cache():
    global _loaded_bundle, _loaded_key
    _loaded_bundle = None
    _loaded_key = None


def get_voice_classifier(force_reload=False):
    """Initialise and cache the Wav2Vec2 model and feature extractor once per process."""
    global _loaded_bundle, _loaded_key

    enable_real, model_path, device_pref = _get_voice_settings()
    key = (enable_real, model_path, (device_pref or "auto").lower())
    if not force_reload and _loaded_bundle is not None and _loaded_key == key:
        return _loaded_bundle

    if not enable_real:
        print("[INFO] Real Wav2Vec2 voice classifier is disabled in config.py (using mock fallback).")
        _loaded_bundle = "MOCK"
        _loaded_key = key
        return _loaded_bundle

    is_explicit_override = model_path != "superb/wav2vec2-base-superb-er"
    try:
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

        device = resolve_voice_device(device_pref)
        resolved_path = model_path
        if not os.path.isdir(model_path):
            try:
                from huggingface_hub import snapshot_download
                resolved_path = snapshot_download(model_path, local_files_only=True)
            except Exception:
                resolved_path = model_path

        print(f"[INFO] Loading Wav2Vec2 voice emotion model='{model_path}' on device={device}...")
        local_only = os.path.isdir(resolved_path)
        fe = Wav2Vec2FeatureExtractor.from_pretrained(resolved_path, local_files_only=local_only)
        model = Wav2Vec2ForSequenceClassification.from_pretrained(resolved_path, local_files_only=local_only).to(device)
        model.eval()
        _loaded_bundle = {
            "model": model,
            "feature_extractor": fe,
            "device": str(device),
            "model_id": os.path.basename(os.path.normpath(model_path)) or model_path,
            "model_path": model_path,
        }
        _loaded_key = key
        print(f"[INFO] Wav2Vec2 voice classifier ready (model={_loaded_bundle['model_id']}, device={device}).")
        return _loaded_bundle
    except Exception as exc:
        print(f"[WARNING] Could not load Wav2Vec2 model '{model_path}': {exc}")
        if is_explicit_override:
            _loaded_bundle = {"error": str(exc), "model_id": model_path}
            _loaded_key = key
            return _loaded_bundle
        _loaded_bundle = "MOCK"
        _loaded_key = key
        return _loaded_bundle


def _compute_vocal_signal_quality(data_16k: np.ndarray) -> float:
    if len(data_16k) == 0:
        return 0.0
    duration = len(data_16k) / 16000.0
    if duration < 0.2:
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(data_16k))))
    if rms < 1e-4:
        return 0.0
    silence_frac = float(np.mean(np.abs(data_16k) < 0.005))
    clip_frac = float(np.mean(np.abs(data_16k) >= 0.99))
    dur_score = min(1.0, duration / 1.5)
    active_score = max(0.0, 1.0 - silence_frac)
    clip_penalty = max(0.0, 1.0 - 5.0 * clip_frac)
    return round(max(0.0, min(1.0, dur_score * (0.5 + 0.5 * active_score) * clip_penalty)), 4)


def predict_voice_emotion_canonical(audio_path, model_id=None, min_duration_sec=0.2, timestamp=None):
    """Return canonical four-class vocal prediction dict (Phase I2)."""
    ts = float(time.time() if timestamp is None else timestamp)
    bundle = get_voice_classifier()

    if bundle == "MOCK":
        mock_res = _predict_mock(None)
        emo = mock_res["emotion"].capitalize()
        conf = float(mock_res["confidence"])
        probs = {e: (conf if e == emo else (1.0 - conf) / 3.0) for e in CANONICAL_EMOTIONS}
        return {
            "probabilities": probs,
            "predicted_emotion": emo,
            "confidence": conf,
            "available": False,
            "signal_quality": 0.0,
            "timestamp": ts,
            "model_id": model_id or "mock_fallback",
            "is_fallback": True,
        }

    if isinstance(bundle, dict) and "error" in bundle:
        return {
            "probabilities": {e: 0.0 for e in CANONICAL_EMOTIONS},
            "predicted_emotion": None,
            "confidence": 0.0,
            "available": False,
            "signal_quality": 0.0,
            "timestamp": ts,
            "model_id": model_id or bundle.get("model_id", "unavailable"),
            "is_fallback": False,
            "error": bundle["error"],
        }

    resolved_model_id = model_id or bundle["model_id"]
    try:
        import math
        import soundfile as sf
        import torch
        from scipy.signal import resample_poly

        data, samplerate = sf.read(audio_path, dtype="float32")
        if len(data) == 0:
            return {
                "probabilities": {e: 0.0 for e in CANONICAL_EMOTIONS},
                "predicted_emotion": None,
                "confidence": 0.0,
                "available": False,
                "signal_quality": 0.0,
                "timestamp": ts,
                "model_id": resolved_model_id,
                "is_fallback": False,
            }

        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if samplerate != 16000:
            g = math.gcd(16000, int(samplerate))
            data = resample_poly(data.astype(np.float32), 16000 // g, int(samplerate) // g).astype(np.float32)
        else:
            data = data.astype(np.float32)

        sig_quality = _compute_vocal_signal_quality(data)
        if len(data) < int(min_duration_sec * 16000) or sig_quality <= 0.0:
            return {
                "probabilities": {e: 0.0 for e in CANONICAL_EMOTIONS},
                "predicted_emotion": None,
                "confidence": 0.0,
                "available": False,
                "signal_quality": sig_quality,
                "timestamp": ts,
                "model_id": resolved_model_id,
                "is_fallback": False,
            }

        fe = bundle["feature_extractor"]
        model = bundle["model"]
        device = bundle["device"]
        inputs = fe(data, sampling_rate=16000, return_tensors="pt", padding=True)
        try:
            dev_inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = model(**dev_inputs).logits[0].detach().cpu()
        except Exception as cuda_exc:
            if str(device).startswith("cuda"):
                print(f"[WARNING] CUDA voice inference failed ({cuda_exc}); recovering on CPU.")
                model = model.to("cpu")
                bundle["device"] = "cpu"
                cpu_inputs = {k: v.to("cpu") for k, v in inputs.items()}
                with torch.no_grad():
                    logits = model(**cpu_inputs).logits[0].detach().cpu()
            else:
                raise
        raw_probs = torch.softmax(logits, dim=-1).numpy()

        id2label = model.config.id2label
        canon_probs = {e: 0.0 for e in CANONICAL_EMOTIONS}
        for idx, p_val in enumerate(raw_probs):
            raw_lbl = str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
            mapped = _LABEL_TO_CANONICAL.get(raw_lbl)
            if mapped in canon_probs:
                canon_probs[mapped] += float(p_val)

        total = sum(canon_probs.values())
        if total <= 0.0 or not all(np.isfinite(v) for v in canon_probs.values()):
            return {
                "probabilities": {e: 0.0 for e in CANONICAL_EMOTIONS},
                "predicted_emotion": None,
                "confidence": 0.0,
                "available": False,
                "signal_quality": 0.0,
                "timestamp": ts,
                "model_id": resolved_model_id,
                "is_fallback": False,
            }

        canon_probs = {k: float(v / total) for k, v in canon_probs.items()}
        best_emo = max(canon_probs, key=canon_probs.get)
        best_conf = float(canon_probs[best_emo])
        return {
            "probabilities": canon_probs,
            "predicted_emotion": best_emo,
            "confidence": best_conf,
            "available": True,
            "signal_quality": sig_quality,
            "timestamp": ts,
            "model_id": resolved_model_id,
            "is_fallback": False,
        }
    except Exception as exc:
        print(f"[WARNING] Voice inference failed: {exc}")
        return {
            "probabilities": {e: 0.0 for e in CANONICAL_EMOTIONS},
            "predicted_emotion": None,
            "confidence": 0.0,
            "available": False,
            "signal_quality": 0.0,
            "timestamp": ts,
            "model_id": resolved_model_id,
            "is_fallback": False,
            "error": str(exc),
        }


def predict_voice_emotion(audio_path, face_emotion=None):
    """Backward-compatible vocal prediction endpoint wrapper."""
    bundle = get_voice_classifier()
    if bundle == "MOCK":
        res = _predict_mock(face_emotion)
        res["fallback"] = True
        return res

    res = predict_voice_emotion_canonical(audio_path)
    if not res["available"] or res["predicted_emotion"] is None:
        fb = _predict_mock(face_emotion)
        fb["fallback"] = True
        return fb

    return {
        "emotion": res["predicted_emotion"].lower(),
        "confidence": round(float(res["confidence"]), 2),
        "fallback": False,
        "probabilities": res["probabilities"],
        "signal_quality": res["signal_quality"],
        "model_id": res["model_id"],
    }


def _predict_mock(face_emotion=None):
    """Robust dynamic heuristic fallback for voice prediction."""
    import random

    if face_emotion:
        face_emo = face_emotion.lower()
        if face_emo in ["happy", "neutral", "sad", "angry"]:
            if random.random() < 0.70:
                return {
                    "emotion": face_emo,
                    "confidence": round(random.uniform(0.65, 0.95), 2),
                    "fallback": True,
                }

    emotions = ["happy", "neutral", "sad", "angry"]
    weights = [0.15, 0.60, 0.15, 0.10]
    emo = random.choices(emotions, weights=weights)[0]
    conf = random.uniform(0.50, 0.85)
    return {"emotion": emo, "confidence": round(conf, 2), "fallback": True}
