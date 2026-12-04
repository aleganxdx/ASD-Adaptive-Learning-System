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

# Adaptive question policy. Supported values: thompson, epsilon-greedy, ucb.
# Keep Thompson as the default so existing learner behavior remains stable.
BANDIT_POLICY = "thompson"
BANDIT_EPSILON = 0.1
BANDIT_UCB_C = 1.4142135623730951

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

# ── Model Path & Production Variants (Experiment L) ───────────────────────────
# Resolved to absolute paths so they work regardless of working directory.
import os as _os
_PROJECT_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
LEGACY_MODEL_PATH = _os.path.join(_PROJECT_ROOT, "model", "emotion_model.h5")
_DEFAULT_F2_PATH = _os.path.join(_PROJECT_ROOT, "model", "experiment_f", "joint_fer_kdef_75_25", "best_model.h5")
_DEFAULT_H3_PATH = _os.path.join(_PROJECT_ROOT, "model", "experiment_h", "h3_wav2vec2_joint_crema_ravdess")

FACIAL_MODEL_VARIANT = _os.environ.get("FACIAL_MODEL_VARIANT", "f2")
VOICE_MODEL_VARIANT = _os.environ.get("VOICE_MODEL_VARIANT", "h3")
FACIAL_DEVICE = _os.environ.get("FACIAL_DEVICE", "cpu")
VOICE_DEVICE = _os.environ.get("VOICE_DEVICE", "auto")

MODEL_PATH = _os.environ.get(
    "EMOTION_MODEL_PATH",
    LEGACY_MODEL_PATH if FACIAL_MODEL_VARIANT == "legacy" else _DEFAULT_F2_PATH,
)
VOICE_MODEL_PATH = _os.environ.get(
    "VOICE_MODEL_PATH",
    "superb/wav2vec2-base-superb-er" if VOICE_MODEL_VARIANT == "legacy" else _DEFAULT_H3_PATH,
)

FUSION_MODE = _os.environ.get("FUSION_MODE", "confidence_weighted")
ENABLE_EXPERIMENTAL_FUSION = _os.environ.get("ENABLE_EXPERIMENTAL_FUSION", "true").lower() in ("1", "true", "yes")
ENABLE_EXPERIMENTAL_ENGAGEMENT = _os.environ.get("ENABLE_EXPERIMENTAL_ENGAGEMENT", "true").lower() in ("1", "true", "yes")
ENGAGEMENT_MODEL_PATH = _os.environ.get("ENGAGEMENT_MODEL_PATH", None)
ENGAGEMENT_MODE = _os.environ.get("ENGAGEMENT_MODE", "canonical_non_penalizing")
ENGAGEMENT_EMA_ALPHA = float(_os.environ.get("ENGAGEMENT_EMA_ALPHA", "0.35"))
ENABLE_EXPERIMENTAL_ADAPTATION = _os.environ.get("ENABLE_EXPERIMENTAL_ADAPTATION", "true").lower() in ("1", "true", "yes")
BKT_PARAMETER_MODE = _os.environ.get("BKT_PARAMETER_MODE", "production")
BANDIT_REWARD_MODE = _os.environ.get("BANDIT_REWARD_MODE", "binary_correctness")
ADAPTIVE_POLICY_MODE = _os.environ.get("ADAPTIVE_POLICY_MODE", "mastery_constrained_thompson")


def get_active_production_config():
    """Return active non-secret runtime configuration summary."""
    return {
        "facial_model_variant": FACIAL_MODEL_VARIANT,
        "facial_model_path": MODEL_PATH,
        "facial_device": FACIAL_DEVICE,
        "voice_model_variant": VOICE_MODEL_VARIANT,
        "voice_model_path": VOICE_MODEL_PATH,
        "voice_device": VOICE_DEVICE,
        "fusion_mode": FUSION_MODE,
        "enable_experimental_fusion": ENABLE_EXPERIMENTAL_FUSION,
        "engagement_mode": ENGAGEMENT_MODE,
        "engagement_ema_alpha": ENGAGEMENT_EMA_ALPHA,
        "enable_experimental_engagement": ENABLE_EXPERIMENTAL_ENGAGEMENT,
        "bkt_parameter_mode": BKT_PARAMETER_MODE,
        "bandit_reward_mode": BANDIT_REWARD_MODE,
        "adaptive_policy_mode": ADAPTIVE_POLICY_MODE,
        "enable_experimental_adaptation": ENABLE_EXPERIMENTAL_ADAPTATION,
    }


# ── Flask / Auth ──────────────────────────────────────────────────────────────
SECRET_KEY = _os.environ.get("SECRET_KEY", "asd-learnadapt-dev-secret-key-2026")
del _PROJECT_ROOT, _DEFAULT_F2_PATH, _DEFAULT_H3_PATH
del _os

# ── Wav2Vec2 Voice Emotion ───────────────────────────────────────────────────
# Set to True to load the 360MB superb/wav2vec2-base-superb-er model.
# Set to False to run in mock mode to save memory (prevents MemoryError on RAM-limited runners).
# When True, also requires: pip install soundfile librosa transformers torch
ENABLE_REAL_WAV2VEC2 = True

