"""
emotion_engine.py — ML Inference Engine
=========================================
Encapsulates model loading, preprocessing, and prediction.

Extracted from app.py to keep the Flask entry point lean and
make the ML logic independently testable.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2

from config import MODEL_PATH, TEMPERATURE, MIN_CONFIDENCE, EMOTIONS


# ── GPU Setup ─────────────────────────────────────────────────────────────────
print("GPUs:", tf.config.list_physical_devices('GPU'))
gpus = tf.config.list_physical_devices('GPU')

if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("[INFO] GPU acceleration enabled")
    except RuntimeError as e:
        print(e)


# ── Load model ONCE at import time ────────────────────────────────────────────
print("[INFO] Loading emotion model...")
model = load_model(MODEL_PATH)

# Dynamically detect model input shape so we support both the old model
# and the new MobileNetV2
MODEL_INPUT_SHAPE = model.input_shape[1:3]  # e.g., (48, 48) or (96, 96)
MODEL_CHANNELS    = model.input_shape[3]    # 1 (Grayscale) or 3 (RGB)

# Warm-up: compile the graph (much faster than first .predict call)
_warmup_input = tf.constant(
    np.zeros((1, MODEL_INPUT_SHAPE[0], MODEL_INPUT_SHAPE[1], MODEL_CHANNELS),
             dtype="float32")
)
model(_warmup_input, training=False)
print(f"[INFO] Model ready. Expected input: {MODEL_INPUT_SHAPE} "
      f"with {MODEL_CHANNELS} channels.")


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess_face(color_face):
    """Resize → RGB/Grayscale (dynamically) → normalise → reshape."""
    face = cv2.resize(color_face, MODEL_INPUT_SHAPE)

    if MODEL_CHANNELS == 1:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    else:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    face = face.astype("float32") / 255.0
    return face.reshape(1, MODEL_INPUT_SHAPE[0], MODEL_INPUT_SHAPE[1],
                        MODEL_CHANNELS)


# ── Prediction ────────────────────────────────────────────────────────────────

def _apply_temperature(logits, temperature):
    """Apply softmax temperature scaling to spread/sharpen the distribution.

    temperature > 1  →  softer distribution (less confident)
    temperature < 1  →  sharper distribution (more confident)
    temperature == 1  →  no change
    """
    if temperature == 1.0:
        return logits
    scaled = logits / temperature
    exp = np.exp(scaled - np.max(scaled))  # numerically stable
    return exp / exp.sum()


def predict_fast(inp):
    """Direct model __call__ with temperature scaling.

    Skips predict() overhead (~3-5× faster for single samples).
    Applies TEMPERATURE from config.py to the raw output.
    """
    tensor = tf.constant(inp, dtype=tf.float32)
    raw = model(tensor, training=False)[0].numpy()
    return _apply_temperature(raw, TEMPERATURE)


def predict_emotion(color_roi):
    """Full pipeline: preprocess face ROI → predict → return (emotion, confidence).

    Returns:
        tuple: (emotion_str, confidence_pct) or (None, 0.0) if below threshold.
    """
    inp = preprocess_face(color_roi)
    probs = predict_fast(inp)

    best_idx  = int(np.argmax(probs))
    best_conf = float(probs[best_idx])

    if best_conf >= MIN_CONFIDENCE:
        return EMOTIONS[best_idx], round(best_conf * 100, 1)
    return None, 0.0


def predict_emotion_canonical(color_roi, signal_quality=1.0, model_id=None, timestamp=None):
    """Return canonical four-class facial prediction dict (Phase I2)."""
    import os
    import time

    ts = float(time.time() if timestamp is None else timestamp)
    resolved_model_id = model_id or os.path.basename(os.path.dirname(MODEL_PATH)) or "facial_cnn"
    if color_roi is None or getattr(color_roi, "size", 0) == 0:
        return {
            "probabilities": {e: 0.0 for e in EMOTIONS},
            "predicted_emotion": None,
            "confidence": 0.0,
            "available": False,
            "signal_quality": 0.0,
            "timestamp": ts,
            "model_id": resolved_model_id,
            "is_fallback": False,
        }

    inp = preprocess_face(color_roi)
    probs = np.asarray(predict_fast(inp), dtype=np.float64)
    probs = np.where(np.isfinite(probs) & (probs >= 0.0), probs, 0.0)
    total = float(np.sum(probs))
    if total <= 0.0:
        return {
            "probabilities": {e: 0.0 for e in EMOTIONS},
            "predicted_emotion": None,
            "confidence": 0.0,
            "available": False,
            "signal_quality": 0.0,
            "timestamp": ts,
            "model_id": resolved_model_id,
            "is_fallback": False,
        }
    probs = probs / total
    best_idx = int(np.argmax(probs))
    best_conf = float(probs[best_idx])
    q = max(0.0, min(1.0, float(signal_quality)))
    return {
        "probabilities": {EMOTIONS[i]: float(probs[i]) for i in range(len(EMOTIONS))},
        "predicted_emotion": EMOTIONS[best_idx],
        "confidence": best_conf,
        "available": True,
        "signal_quality": q,
        "timestamp": ts,
        "model_id": resolved_model_id,
        "is_fallback": False,
    }
