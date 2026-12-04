"""Stationary Bernoulli Bandit Simulations (Phase K10-K11)."""

import json
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from bandit_policies import choose_arm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_JSON = os.path.join(PROJECT_ROOT, "model", "experiment_k", "bandit_simulation_results.json")


def run_env(env_name: str, arm_probs: dict[str, float], n_seeds: int = 100, horizon: int = 500):
    arms = list(arm_probs.keys())
    opt_p = max(arm_probs.values())
    opt_arm = max(arm_probs, key=arm_probs.get)
    policies = ["random", "greedy", "epsilon-greedy", "ucb", "thompson"]

    out = {"arm_probabilities": arm_probs, "n_seeds": n_seeds, "horizon": horizon, "policies": {}}
    for pol in policies:
        cum_rewards, mean_rewards, regrets, opt_freqs, lat_ms = [], [], [], [], []
        for seed in range(n_seeds):
            rng = random.Random(20261127 + seed)
            stats = {a: (0, 0.0) for a in arms}
            tot_r, tot_reg, opt_cnt = 0.0, 0.0, 0
            t0 = time.perf_counter()
            for _ in range(horizon):
                if pol == "random":
                    chosen = rng.choice(arms)
                elif pol == "greedy":
                    chosen = choose_arm("epsilon-greedy", stats, epsilon=0.0, rng=rng)
                elif pol == "epsilon-greedy":
                    chosen = choose_arm("epsilon-greedy", stats, epsilon=0.10, rng=rng)
                elif pol == "ucb":
                    chosen = choose_arm("ucb", stats, ucb_c=math.sqrt(2), rng=rng)
                else:
                    chosen = choose_arm("thompson", stats, rng=rng)

                p_arm = arm_probs[chosen]
                rew = 1.0 if rng.random() < p_arm else 0.0
                c, s = stats[chosen]
                stats[chosen] = (c + 1, s + rew)
                tot_r += rew
                tot_reg += opt_p - p_arm
                if chosen == opt_arm:
                    opt_cnt += 1
            lat_ms.append(((time.perf_counter() - t0) * 1000.0) / horizon)
            cum_rewards.append(tot_r)
            mean_rewards.append(tot_r / horizon)
            regrets.append(tot_reg)
            opt_freqs.append(opt_cnt / horizon)

        out["policies"][pol] = {
            "mean_reward": round(float(np.mean(mean_rewards)), 4),
            "cumulative_reward_mean": round(float(np.mean(cum_rewards)), 2),
            "cumulative_regret_mean": round(float(np.mean(regrets)), 2),
            "cumulative_regret_std": round(float(np.std(regrets)), 2),
            "optimal_arm_freq": round(float(np.mean(opt_freqs)), 4),
            "decision_latency_ms": round(float(np.mean(lat_ms)), 5),
        }
    return out


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    envs = {
        "separated_4_arms": {"arm_1": 0.25, "arm_2": 0.45, "arm_3": 0.65, "arm_4": 0.80},
        "close_4_arms": {"arm_1": 0.50, "arm_2": 0.55, "arm_3": 0.60, "arm_4": 0.64},
        "many_8_arms": {f"arm_{i}": round(0.20 + 0.08 * i, 2) for i in range(8)},
    }
    res = {
        "note": "Synthetic stationary Bernoulli bandit simulations (not human learner data)",
        "environments": {k: run_env(k, v) for k, v in envs.items()},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res["environments"]["separated_4_arms"]["policies"], indent=2))


if __name__ == "__main__":
    main()
