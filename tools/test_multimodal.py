"""Unit checks for modality fusion and optional gaze fallback."""

import unittest

from backend.multimodal import engagement_score, fuse_emotion, response_time_score
from backend.gaze_tracker import GazeTracker


class MultimodalTests(unittest.TestCase):
    def test_fusion_prefers_more_confident_modality(self):
        self.assertEqual(fuse_emotion("Happy", 0.2, "Sad", 0.9), "Sad")

    def test_fallback_voice_is_excluded_by_zero_confidence(self):
        self.assertEqual(fuse_emotion("Happy", 0.8, "Angry", 0), "Happy")

    def test_engagement_uses_available_modalities_and_bounds_score(self):
        score, features = engagement_score(
            face_emotion="Happy", face_confidence=1.0,
            gaze_score=100, gaze_confidence=1.0,
            task_accuracy=80, response_time_score=75, interaction_score=100,
        )
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)
        self.assertIn("gaze", features)
        self.assertIn("task_performance", features)

    def test_missing_modalities_do_not_claim_a_score(self):
        self.assertEqual(engagement_score(), (None, []))

    def test_response_time_missing_or_invalid_is_omitted(self):
        self.assertIsNone(response_time_score(0, 10))
        self.assertEqual(response_time_score(10_000, 10), 100)

    def test_gaze_tracker_reports_optional_availability(self):
        tracker = GazeTracker()
        if not tracker.available:
            self.assertIsNone(tracker.estimate_screen_gaze(None))
        tracker.close()


if __name__ == "__main__":
    unittest.main()
