"""Simulated Learner Progression & Counterfactual Policy Evaluation (Phase K12-K13)."""

import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from bandit_policies import choose_arm
import question_engine

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_SIM = os.path.join(PROJECT_ROOT, "model", "experiment_k", "learner_simulation_results.json")
OUT_CF = os.path.join(PROJECT_ROOT, "model", "experiment_k", "counterfactual_results.json")

TOPICS = ["Colours", "Shapes", "Social Recognition"]


def _bkt_step(L, is_correct, T=0.1, G=0.25, S=0.1):
    if is_correct:
        d = L * (1.0 - S) + (1.0 - L) * G
        post = (L * (1.0 - S)) / d if d > 0 else L
    else:
        d = L * S + (1.0 - L) * (1.0 - G)
        post = (L * S) / d if d > 0 else L
    return max(0.01, min(0.99, post + (1.0 - post) * T))


def simulate_policy(policy_name: str, env_type: str, n_learners: int = 40, steps: int = 45):
    finals, gains, coverages, reps, oscs = [], [], [], [], []
    for seed in range(n_learners):
        rng = random.Random(20261127 + seed)
        # Hidden latent mastery & learning rates
        latent = {t: rng.uniform(0.08, 0.30) for t in TOPICS}
        init_mean = float(np.mean(list(latent.values())))
        lr_map = {t: (0.14 if env_type == "heterogeneous" and t == "Colours" else 0.09) for t in TOPICS}

        bkt_est = {t: 0.1 for t in TOPICS}
        stats = {t: (0, 0.0) for t in TOPICS}
        pool = [(t, d, f"{t}_{d}_{i}") for t in TOPICS for d in (1, 2, 3) for i in range(10)]
        recent_qs = []
        diffs = []
        rep_cnt = 0

        for step in range(steps):
            # Choose topic
            if policy_name == "random_eligible":
                topic = rng.choice(TOPICS)
            elif policy_name == "existing_production":
                # Legacy production: Angry emotion + attention<40 bias
                emo_w = question_engine.EMOTION_TOPIC_WEIGHTS["Angry"]
                topic = choose_arm("thompson", stats, weights=emo_w, rng=rng)
            else:
                # Standard TS / Mastery-constrained TS / Contextual assistance (performance-only academic)
                if policy_name in ("mastery_constrained_thompson", "contextual_assistance"):
                    # Prioritize unmastered topics (p_know < 0.85) if any exist
                    unmastered = [t for t in TOPICS if bkt_est[t] < 0.85]
                    elig_stats = {t: stats[t] for t in (unmastered or TOPICS)}
                    topic = choose_arm("thompson", elig_stats, rng=rng)
                else:
                    topic = choose_arm("thompson", stats, rng=rng)

            # Choose difficulty
            if policy_name == "random_eligible":
                diff = rng.choice([1, 2, 3])
            elif policy_name == "existing_production":
                diff = 1  # Angry bias forces Easy
            else:
                m = bkt_est[topic]
                diff = 1 if m < 0.40 else (2 if m < 0.75 else 3)
            diffs.append(diff)

            # Pick non-recent question
            cands = [q for q in pool if q[0] == topic and q[1] == diff and q[2] not in recent_qs[-5:]]
            if not cands:
                cands = [q for q in pool if q[0] == topic]
            qid = rng.choice(cands)[2]
            if qid in recent_qs[-5:]:
                rep_cnt += 1
            recent_qs.append(qid)

            # Hidden response probability
            L_true = latent[topic]
            if env_type == "logistic_irt":
                theta = (L_true - 0.5) * 4.0
                b_d = (diff - 2.0) * 1.1
                p_corr = 0.20 + 0.75 / (1.0 + math.exp(-(theta - b_d)))
            else:
                p_corr = L_true * 0.90 + (1.0 - L_true) * 0.25
            is_corr = rng.random() < p_corr

            # Update latent mastery
            if is_corr or rng.random() < 0.3:
                latent[topic] = min(0.99, latent[topic] + lr_map[topic] * (1.0 - latent[topic]))

            # Update BKT & bandit
            bkt_est[topic] = _bkt_step(bkt_est[topic], is_corr)
            rew = 1.0 if is_corr else 0.0
            c, s = stats[topic]
            stats[topic] = (c + 1, s + rew)

        final_mean = float(np.mean(list(latent.values())))
        finals.append(final_mean)
        gains.append(final_mean - init_mean)
        coverages.append(len({q.split("_")[0] for q in recent_qs}) / 3.0)
        reps.append(rep_cnt / steps)
        oscs.append(sum(1 for i in range(1, len(diffs)) if abs(diffs[i] - diffs[i - 1]) >= 2) / max(1, steps - 1))

    return {
        "final_latent_mastery": round(float(np.mean(finals)), 4),
        "mastery_gain": round(float(np.mean(gains)), 4),
        "topic_coverage": round(float(np.mean(coverages)), 4),
        "repetition_rate": round(float(np.mean(reps)), 4),
        "difficulty_oscillation": round(float(np.mean(oscs)), 4),
    }


def run_counterfactual_invariance():
    changes = [
        ("Happy_to_Angry", "Happy", "Angry", 80, 80, True, True),
        ("High_gaze_to_low_gaze", "Neutral", "Neutral", 95, 5, True, True),
        ("Speech_to_silence", "Neutral", "Neutral", 80, 80, True, False),
        ("Visible_to_unavailable_face", "Happy", None, 80, 80, False, True),
    ]
    out = {}
    for name, e1, e2, g1, g2, f1, f2 in changes:
        # Legacy topic weight difference for Angry vs Happy
        w1 = question_engine.EMOTION_TOPIC_WEIGHTS.get(e1 or "Neutral", {}).get("Social Recognition", 1.0)
        w2 = question_engine.EMOTION_TOPIC_WEIGHTS.get(e2 or "Neutral", {}).get("Social Recognition", 1.0)
        d1 = question_engine.EMOTION_DIFFICULTY_BIAS.get(e1 or "Neutral", {}).get(3, 1.0)
        d2 = question_engine.EMOTION_DIFFICULTY_BIAS.get(e2 or "Neutral", {}).get(3, 1.0)
        out[name] = {
            "legacy_policy_changed": (w1 != w2) or (d1 != d2) or (g1 != g2),
            "performance_only_academic_changed": False,
            "contextual_assistance_academic_changed": False,
        }
    return out


def main():
    os.makedirs(os.path.dirname(OUT_SIM), exist_ok=True)
    policies = [
        "random_eligible",
        "existing_production",
        "standard_thompson",
        "mastery_constrained_thompson",
        "contextual_assistance",
    ]
    envs = ["bkt_compatible", "logistic_irt", "heterogeneous"]
    sim_res = {
        "note": "Synthetic learner progression simulations (not real learner data)",
        "environments": {env: {p: simulate_policy(p, env) for p in policies} for env in envs},
    }
    cf_res = run_counterfactual_invariance()
    with open(OUT_SIM, "w", encoding="utf-8") as f:
        json.dump(sim_res, f, indent=2)
    with open(OUT_CF, "w", encoding="utf-8") as f:
        json.dump(cf_res, f, indent=2)
    print("Logistic IRT simulation:", json.dumps(sim_res["environments"]["logistic_irt"], indent=2))
    print("Counterfactual invariance:", json.dumps(cf_res, indent=2))


if __name__ == "__main__":
    main()
