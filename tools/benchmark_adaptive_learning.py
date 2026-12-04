"""Adaptive Learning Scalability & Runtime Benchmark (Phase K17)."""

import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from bandit_policies import choose_arm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_JSON = os.path.join(PROJECT_ROOT, "model", "experiment_k", "runtime_benchmark.json")


def bkt_step(L, is_corr, T=0.1, G=0.25, S=0.1):
    p_c = L * (1.0 - S) + (1.0 - L) * G
    post = (L * (1.0 - S)) / p_c if is_corr else (L * S) / (1.0 - p_c)
    return p_c, max(0.01, min(0.99, post + (1.0 - post) * T))


def bench_scale(n_topics: int, n_questions: int, n_iters: int = 200):
    rng = random.Random(20261127)
    topics = [f"topic_{i}" for i in range(n_topics)]
    stats = {t: (rng.randint(1, 20), float(rng.randint(0, 10))) for t in topics}
    questions = [(topics[i % n_topics], (i % 3) + 1, f"q_{i}") for i in range(n_questions)]
    recent = set(f"q_{i}" for i in range(min(5, n_questions)))

    t0 = time.perf_counter()
    for _ in range(n_iters):
        L = 0.25
        _, _ = bkt_step(L, True)
        chosen_t = choose_arm("thompson", stats, rng=rng)
        cands = [q for q in questions if q[0] == chosen_t and q[1] == 1 and q[2] not in recent]
        _ = rng.choice(cands) if cands else questions[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "n_topics": n_topics,
        "n_questions": n_questions,
        "iterations": n_iters,
        "mean_decision_ms": round(elapsed_ms / n_iters, 4),
    }


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    workloads = [(3, 90), (10, 500), (50, 1000), (100, 5000)]
    results = [bench_scale(t, q) for t, q in workloads]
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"scalability_workloads": results}, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
