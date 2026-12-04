"""Dependency-light checks for the learned engagement feature schema."""

import unittest
import numpy as np

from backend.engagement_model import FEATURE_NAMES, encode_features
from backend.multimodal import engagement_score


class EngagementModelFeatureTests(unittest.TestCase):
    def test_feature_vector_matches_declared_stable_schema(self):
        vector = encode_features({
            "face_emotion": "Happy", "voice_emotion": "Sad",
            "face_confidence": 0.8, "voice_confidence": 0.6,
            "gaze_score": 75, "gaze_confidence": 0.9,
            "task_accuracy": 60, "response_time_score": 50,
            "interaction_score": 100,
        })
        self.assertEqual(vector.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.isfinite(vector).all())
        self.assertEqual(vector[FEATURE_NAMES.index("face_emotion_happy")], 1)

    def test_missing_inputs_remain_missing_for_training_imputer(self):
        vector = encode_features({})
        self.assertTrue(np.isnan(vector).any())

    def test_runtime_stays_available_without_a_trained_artifact(self):
        score, features = engagement_score(
            face_emotion="Happy", face_confidence=1,
            gaze_score=80, gaze_confidence=0.9,
        )
        self.assertIsNotNone(score)
        self.assertIn("face", features)
        self.assertIn("gaze", features)


if __name__ == "__main__":
    unittest.main()
