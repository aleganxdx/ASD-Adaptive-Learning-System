"""Reproducible synthetic comparison of three bandit policies.

This is an algorithm sanity check on a stationary Bernoulli toy problem. It is
not evidence of learner engagement or educational effectiveness.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.bandit_policies import choose_arm


MEANS = {"Colours": 0.72, "Shapes": 0.54, "Social Recognition": 0.36}
POLICIES = ("thompson", "epsilon-greedy", "ucb")


def run_comparison(rounds=500, repetitions=100, seed=20261025):
    rows = []
    for policy in POLICIES:
        rewards_total = regret_total = optimal_picks = 0
        for repetition in range(repetitions):
            # Same repetition seed across policies gives paired random streams.
            rng = random.Random(seed + repetition)
            stats = {arm: (0, 0.0) for arm in MEANS}
            rewards = regret = optimal = 0
            for _ in range(rounds):
                arm = choose_arm(policy, stats, epsilon=0.1, ucb_c=2 ** 0.5, rng=rng)
                reward = 1 if rng.random() < MEANS[arm] else 0
                count, reward_sum = stats[arm]
                stats[arm] = (count + 1, reward_sum + reward)
                rewards += reward
                regret += max(MEANS.values()) - MEANS[arm]
                optimal += arm == max(MEANS, key=MEANS.get)
            rewards_total += rewards
            regret_total += regret
            optimal_picks += optimal
        denominator = rounds * repetitions
        rows.append({
            "policy": policy,
            "rounds_per_run": rounds,
            "repetitions": repetitions,
            "mean_reward_per_round": rewards_total / denominator,
            "mean_cumulative_regret_per_run": regret_total / repetitions,
            "optimal_arm_rate": optimal_picks / denominator,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--output", type=Path, default=ROOT / "eval_reports" / "bandit_policy_comparison.csv")
    args = parser.parse_args()
    if args.rounds <= 0 or args.repetitions <= 0:
        parser.error("rounds and repetitions must be positive")
    rows = run_comparison(args.rounds, args.repetitions, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Synthetic comparison written to {args.output}")
    print("Policy             Mean reward    Mean regret/run    Optimal-arm rate")
    for row in rows:
        print(f"{row['policy']:<18} {row['mean_reward_per_round']:.4f}         "
              f"{row['mean_cumulative_regret_per_run']:.2f}             {row['optimal_arm_rate']:.3f}")
    print("Synthetic stationary bandit only; not a learner study or efficacy result.")


if __name__ == "__main__":
    main()
