"""
config.py — Single Source of Truth for All Constants
=====================================================
Every tuning knob, emotion mapping, and content rule lives here.
Import from this file instead of scattering magic numbers in app.py.

WHY THIS FILE EXISTS:
  Before: Constants were buried inside app.py (lines 70–135), making it
  hard to find, adjust, or explain during a viva. Duplicate copies
  existed in attention_tracker.py and content_selector.py with
  DIFFERENT values, causing subtle bugs.

  After: One file, one truth. Change a threshold here and every
  module picks it up automatically.

MODEL NOTE (4-class):
  The trained model outputs 4 classes in alphabetical folder order:
    Index 0 → Angry   (dataset/train/angry)
    Index 1 → Happy   (dataset/train/happy)
    Index 2 → Neutral (dataset/train/neutral)
    Index 3 → Sad     (dataset/train/sad)
"""

# ── Emotion Labels (must match model output order) ────────────────────────────
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]

EMOTION_EMOJI = {
    "Angry":   "😠",
    "Happy":   "😊",
    "Neutral": "😐",
    "Sad":     "😢",
}

# ── Adaptive Content Map ──────────────────────────────────────────────────────
# Maps each detected emotion to the learning content the system should display.
# Used by the Contextual Bandit section of the dashboard.
CONTENT_MAP = {
    "Happy": {
        "title": "Visual Flashcards",
        "mode":  "visual",
        "difficulty": "Medium",
        "desc":  "Bright image cards with shape & colour matching. "
                 "Reward sounds on correct answers.",
    },
    "Neutral": {
        "title": "Reading & Matching",
        "mode":  "visual",
        "difficulty": "Medium",
        "desc":  "Letter and word matching tasks. Standard calm pacing.",
    },
    "Sad": {
        "title": "Calm Mode — Colours",
        "mode":  "calm",
        "difficulty": "Easy",
        "desc":  "Soothing colour identification. Gentle audio. "
                 "Encouragement messages shown.",
    },
    "Angry": {
        "title": "Sensory Break",
        "mode":  "break",
        "difficulty": "Easy",
        "desc":  "Switching to 2-minute breathing break. "
                 "Soft animation guide.",
    },
}

# ── Attention Score Mapping ───────────────────────────────────────────────────
# Each emotion maps to a baseline attention/engagement score (0–100).
# These are averaged over a rolling window to produce the live Attention %.
ATTENTION_MAP = {
    "Happy":   90,
    "Neutral":  65,
    "Sad":      35,
    "Angry":    10,
}
CAMERA_WIDTH      = 640   # Match camera_test.py default for reliable detection
CAMERA_HEIGHT     = 480   # Match camera_test.py default for reliable detection

# ── AI Pipeline Tuning Knobs ─────────────────────────────────────────────────
DETECTOR_TYPE     = "haar"   # "dnn" or "haar"
FRAME_SKIP        = 2       # Run face detection + CNN every 2nd frame (fast reaction)
SMOOTH_WINDOW     = 3       # Majority-vote smoothing window
MIN_CONFIDENCE    = 0.25    # Minimum confidence threshold for predictions
TEMPERATURE       = 1.0     # No rescaling (model already softmax)

# ── Face Detection Tuning ─────────────────────────────────────────────────────
DETECTION_SCALE   = 0.5    # Detect on 320×240 — fast AND reliable
CASCADE_SCALE     = 1.3    # Haar scaleFactor (matches camera_test.py)
CASCADE_NEIGHBORS = 4      # Haar minNeighbors (matches camera_test.py)
CASCADE_MIN_SIZE  = (30, 30)  # Minimum face size (matches camera_test.py)

# ── Attention Scoring ─────────────────────────────────────────────────────────
ATTENTION_WINDOW  = 6      # Small window → attention reacts quickly to emotion changes

# ── Encoding / Streaming ─────────────────────────────────────────────────────
ENCODE_SKIP       = 2      # Encode JPEG every 2nd frame for smooth video
JPEG_QUALITY      = 50     # Better quality for clearer face feed

# ── Model Path ────────────────────────────────────────────────────────────────
# Resolved to an absolute path so it works regardless of the working directory
# (e.g. when running tests from the project root vs. from backend/).
import os as _os
MODEL_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model", "emotion_model.h5")
del _os

# ── Flask / Auth ──────────────────────────────────────────────────────────────
SECRET_KEY = "asd-learnadapt-dev-secret-key-2026"

# ── Wav2Vec2 Voice Emotion ───────────────────────────────────────────────────
# Set to True to load the 360MB superb/wav2vec2-base-superb-er model.
# Set to False to run in mock mode to save memory (prevents MemoryError on RAM-limited runners).
# When True, also requires: pip install soundfile librosa transformers torch
ENABLE_REAL_WAV2VEC2 = False

