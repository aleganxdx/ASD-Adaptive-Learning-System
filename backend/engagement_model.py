"""Feature encoding and optional local inference for a learned engagement model.

The persisted artifact is produced by tools/train_engagement_model.py from
human-labeled data. No artifact is shipped, so runtime uses the documented
heuristic until a model has been trained and copied into model/.
"""

from pathlib import Path
import os

import numpy as np


EMOTIONS = ("Angry", "Happy", "Neutral", "Sad")
NUMERIC_FEATURES = (
    "face_confidence", "voice_confidence", "gaze_score", "gaze_confidence",
    "task_accuracy", "response_time_score", "interaction_score",
)
FEATURE_NAMES = tuple(
    [f"{modality}_emotion_{emotion.lower()}"
     for modality in ("face", "voice") for emotion in EMOTIONS]
    + list(NUMERIC_FEATURES)
)


def encode_features(row):
    """Return the fixed-order numeric vector shared by training and runtime."""
    encoded = []
    for modality in ("face", "voice"):
        emotion = row.get(f"{modality}_emotion")
        encoded.extend(1.0 if emotion == label else 0.0 for label in EMOTIONS)
    for name in NUMERIC_FEATURES:
        value = row.get(name)
        try:
            number = float(value) if value not in (None, "") else float("nan")
        except (TypeError, ValueError):
            number = float("nan")
        if np.isfinite(number) and name not in ("face_confidence", "voice_confidence", "gaze_confidence"):
            number = max(0.0, min(100.0, number))
        elif np.isfinite(number):
            number = max(0.0, min(1.0, number))
        encoded.append(number)
    return np.asarray(encoded, dtype=float)


class LearnedEngagementPredictor:
    """Lazy-load the local model artifact once per process."""

    def __init__(self, artifact_path=None):
        self.artifact_path = Path(artifact_path or Path(__file__).resolve().parents[1] / "model" / "engagement_model.joblib")
        self._pipeline = None
        self._mtime = None

    def predict_score(self, row):
        if not self.artifact_path.is_file():
            return None
        mtime = self.artifact_path.stat().st_mtime
        if self._pipeline is None or self._mtime != mtime:
            try:
                import joblib
                artifact = joblib.load(self.artifact_path)
                if artifact.get("feature_names") != list(FEATURE_NAMES):
                    return None
                self._pipeline = artifact["pipeline"]
                self._mtime = mtime
            except Exception as exc:
                print(f"[WARN] Engagement model unavailable; using heuristic: {exc}")
                self._pipeline = None
                return None
        probabilities = self._pipeline.predict_proba([encode_features(row)])[0]
        classes = list(self._pipeline.classes_)
        if 1 not in classes:
            return None
        return round(float(probabilities[classes.index(1)]) * 100)


_predictor = LearnedEngagementPredictor()


def predict_learned_engagement(row):
    """Return model probability for engaged (0..100), or None if unavailable."""
    return _predictor.predict_score(row)
