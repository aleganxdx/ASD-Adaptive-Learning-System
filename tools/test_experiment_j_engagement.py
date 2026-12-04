import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import config
from engagement_model import FEATURE_NAMES, encode_features
from multimodal import EngagementTemporalSmoother, engagement_score, estimate_engagement_canonical


class TestExperimentJEngagement(unittest.TestCase):
    def test_production_defaults_unchanged(self):
        self.assertTrue(config.ENABLE_EXPERIMENTAL_ENGAGEMENT)
        self.assertIsNone(config.ENGAGEMENT_MODEL_PATH)
        self.assertEqual(config.ENGAGEMENT_MODE, "canonical_non_penalizing")
        self.assertEqual(config.ENGAGEMENT_EMA_ALPHA, 0.35)

    def test_feature_ordering_and_bounds(self):
        self.assertEqual(len(FEATURE_NAMES), 15)
        vec = encode_features({
            "face_emotion": "Happy", "face_confidence": 1.5,
            "voice_emotion": "Neutral", "voice_confidence": -0.2,
            "gaze_score": 120, "gaze_confidence": 0.8,
            "task_accuracy": 95, "response_time_score": 80, "interaction_score": 100,
        })
        self.assertEqual(len(vec), 15)
        self.assertEqual(vec[1], 1.0)
        self.assertEqual(vec[8], 1.0)
        self.assertEqual(vec[9], 0.0)
        self.assertEqual(vec[10], 100.0)

    def test_missing_nan_inf_and_unavailable_states(self):
        now = 1000.0
        unavail = estimate_engagement_canonical(now_ts=now)
        self.assertFalse(unavail["available"])
        self.assertIsNone(unavail["engagement_score"])
        self.assertEqual(unavail["engagement_level"], "Unknown")

        nan_res = estimate_engagement_canonical(
            task_accuracy=float("nan"),
            interaction_score=float("inf"),
            face_available=True,
            face_confidence=float("nan"),
            now_ts=now,
        )
        self.assertFalse(nan_res["available"])
        self.assertIsNone(nan_res["engagement_score"])

    def test_counterfactual_no_atypical_penalties(self):
        now = 1000.0
        scores = []
        for emo in ("Happy", "Neutral", "Sad", "Angry"):
            res = estimate_engagement_canonical(
                face_available=True, face_emotion=emo, face_confidence=0.9,
                task_accuracy=80, interaction_score=100, now_ts=now,
            )
            self.assertTrue(res["available"])
            scores.append(res["engagement_score"])
        # Canonical estimator must not penalize Sad/Angry vs Happy
        self.assertEqual(len(set(scores)), 1)

        # Interaction-only without face/voice/gaze
        inter_only = estimate_engagement_canonical(task_accuracy=80, interaction_score=100, now_ts=now)
        self.assertTrue(inter_only["available"])
        self.assertGreaterEqual(inter_only["engagement_score"], 0.80)

    def test_temporal_smoothing_and_session_isolation(self):
        sm = EngagementTemporalSmoother(method="ema", alpha=0.5, window_size=5)
        s1_a = sm.update(0.8, session_id="child_1")
        s2_a = sm.update(0.2, session_id="child_2")
        self.assertEqual(s1_a, 0.8)
        self.assertEqual(s2_a, 0.2)
        s1_b = sm.update(0.6, session_id="child_1")
        self.assertAlmostEqual(s1_b, 0.7, places=4)
        sm.reset("child_1")
        self.assertEqual(sm.update(0.4, session_id="child_1"), 0.4)
        self.assertIsNone(sm.update(None, session_id="child_1"))

    def test_stale_observations_excluded(self):
        now = 1000.0
        res = estimate_engagement_canonical(
            face_available=True, face_emotion="Happy", face_confidence=0.9, face_timestamp=now - 100.0,
            voice_available=True, voice_emotion="Sad", voice_confidence=0.9, voice_timestamp=now - 100.0,
            task_accuracy=80, interaction_score=100, now_ts=now, max_age_sec=30.0,
        )
        self.assertTrue(res["available"])
        self.assertIn("visual_behaviour", res["missing_signals"])
        self.assertIn("voice_participation", res["missing_signals"])

    def test_bkt_and_reward_unchanged(self):
        import question_engine
        r_true = question_engine.calculate_reward(True, 80, "Neutral", 3000, 10)
        r_false = question_engine.calculate_reward(False, 80, "Happy", 3000, 10)
        self.assertEqual(r_true, 1.0)
        self.assertEqual(r_false, 0.0)


if __name__ == "__main__":
    unittest.main()
