"""Small, dependency-free policies for selecting a bandit arm.

Stats are ``arm -> (number of observations, sum of rewards)``. Rewards should
be bounded in [0, 1]. This module supports reproducible offline comparisons
and the question selector; it does not claim learner outcome validation.
"""

import math
import random


def choose_arm(policy, stats, *, weights=None, epsilon=0.1, ucb_c=math.sqrt(2), rng=None):
    """Choose an arm using Thompson Sampling, epsilon-greedy, or UCB1.

    ``weights`` are optional positive contextual multipliers used by the
    question selector. Pass a ``random.Random`` instance for reproducibility.
    """
    if not stats:
        raise ValueError("stats must contain at least one arm")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between 0 and 1")
    if ucb_c < 0:
        raise ValueError("ucb_c must be non-negative")

    rng = rng or random
    policy = policy.strip().lower().replace("_", "-")
    arms = list(stats)
    weights = weights or {}

    def contextual_weight(arm):
        value = float(weights.get(arm, 1.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError("arm weights must be finite and non-negative")
        return value

    def pick_tie(scores):
        best = max(scores.values())
        return rng.choice([arm for arm, score in scores.items() if score == best])

    if policy in ("thompson", "thompson-sampling"):
        scores = {}
        for arm, (count, reward_sum) in stats.items():
            alpha = float(reward_sum) + 1.0
            beta = max(1.0, float(count) - float(reward_sum) + 1.0)
            scores[arm] = rng.betavariate(alpha, beta) * contextual_weight(arm)
        return pick_tie(scores)

    if policy in ("epsilon-greedy", "eps-greedy"):
        if rng.random() < epsilon:
            # Uniform exploration makes the comparison policy explicit.
            return rng.choice(arms)
        scores = {
            arm: (float(reward_sum) / count if count else 0.0) * contextual_weight(arm)
            for arm, (count, reward_sum) in stats.items()
        }
        return pick_tie(scores)

    if policy in ("ucb", "ucb1", "upper-confidence-bound"):
        untried = [arm for arm, (count, _) in stats.items() if count == 0]
        if untried:
            return rng.choice(untried)
        total = sum(count for count, _ in stats.values())
        scores = {
            arm: (float(reward_sum) / count + ucb_c * math.sqrt(math.log(max(total, 1)) / count))
            * contextual_weight(arm)
            for arm, (count, reward_sum) in stats.items()
        }
        return pick_tie(scores)

    raise ValueError("policy must be 'thompson', 'epsilon-greedy', or 'ucb'")
