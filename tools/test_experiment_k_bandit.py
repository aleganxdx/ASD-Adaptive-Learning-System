import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from bandit_policies import choose_arm
import question_engine


class TestExperimentKBandit(unittest.TestCase):
    def test_beta_bernoulli_reproducibility_and_validation(self):
        stats = {"Colours": (5, 4.0), "Shapes": (5, 1.0), "Social Recognition": (0, 0.0)}
        a1 = choose_arm("thompson", stats, rng=random.Random(20261127))
        a2 = choose_arm("thompson", stats, rng=random.Random(20261127))
        self.assertEqual(a1, a2)
        with self.assertRaises(ValueError):
            choose_arm("thompson", {})
        with self.assertRaises(ValueError):
            choose_arm("thompson", stats, weights={"Colours": -1.0})

    def test_legacy_reward_saturation_verified(self):
        # Legacy calculate_reward clips to 1.0 when is_correct=True, making bonuses redundant
        for emo in ("Happy", "Neutral", "Sad", "Angry", None):
            r_fast = question_engine.calculate_reward(True, 90, emo, 1000, 10)
            r_slow = question_engine.calculate_reward(True, 10, emo, 50000, 10)
            self.assertEqual(r_fast, 1.0)
            self.assertEqual(r_slow, 1.0)
            r_wrong = question_engine.calculate_reward(False, 90, emo, 1000, 10)
            self.assertEqual(r_wrong, 0.0)


if __name__ == "__main__":
    unittest.main()
