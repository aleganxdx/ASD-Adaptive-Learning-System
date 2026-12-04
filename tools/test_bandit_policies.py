"""Fast unit tests for the dependency-free bandit policy helper."""

import random
import unittest

from backend.bandit_policies import choose_arm


class BanditPolicyTests(unittest.TestCase):
    def test_thompson_reproducible_with_seeded_rng(self):
        stats = {"a": (4, 3.0), "b": (4, 1.0)}
        self.assertEqual(
            choose_arm("thompson", stats, rng=random.Random(7)),
            choose_arm("thompson", stats, rng=random.Random(7)),
        )

    def test_epsilon_zero_exploits_best_empirical_arm(self):
        stats = {"a": (10, 2.0), "b": (10, 9.0)}
        self.assertEqual(choose_arm("epsilon-greedy", stats, epsilon=0, rng=random.Random(2)), "b")

    def test_epsilon_one_explores(self):
        arms = {"a": (3, 3.0), "b": (3, 0.0)}
        self.assertEqual(choose_arm("epsilon-greedy", arms, epsilon=1, rng=random.Random(1)), "a")

    def test_ucb_selects_an_untried_arm_first(self):
        arms = {"a": (5, 4.0), "b": (0, 0.0)}
        self.assertEqual(choose_arm("ucb", arms, rng=random.Random(1)), "b")

    def test_context_weight_changes_greedy_choice(self):
        arms = {"a": (10, 7.0), "b": (10, 6.0)}
        self.assertEqual(choose_arm("epsilon-greedy", arms, epsilon=0, weights={"b": 2}), "b")

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            choose_arm("unknown", {"a": (0, 0)})
        with self.assertRaises(ValueError):
            choose_arm("ucb", {}, rng=random.Random(0))
        with self.assertRaises(ValueError):
            choose_arm("epsilon-greedy", {"a": (0, 0)}, epsilon=2)


if __name__ == "__main__":
    unittest.main()
