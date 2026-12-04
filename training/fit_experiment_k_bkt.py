import json
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "knowledge_tracing", "manifests")
OUT_DIR = os.path.join(PROJECT_ROOT, "model", "experiment_k")


def seq_nll(params, sequences):
    L0, T, G, S = params
    if G + S >= 0.95:
        return 1e9
    total_nll = 0.0
    total_n = 0
    for seq in sequences:
        L = L0
        for y in seq:
            p_c = L * (1.0 - S) + (1.0 - L) * G
            p_c = min(1.0 - 1e-9, max(1e-9, p_c))
            total_nll -= np.log(p_c) if y == 1 else np.log(1.0 - p_c)
            total_n += 1
            if y == 1:
                post = (L * (1.0 - S)) / p_c
            else:
                post = (L * S) / (1.0 - p_c)
            L = post + (1.0 - post) * T
    return total_nll / max(1, total_n)


def fit_bkt_sequences(sequences, starts=None):
    if starts is None:
        starts = [
            [0.25, 0.10, 0.20, 0.10],
            [0.10, 0.15, 0.25, 0.15],
            [0.40, 0.08, 0.15, 0.12],
        ]
    bounds = [(0.01, 0.90), (0.005, 0.50), (0.01, 0.45), (0.01, 0.45)]
    best_res = None
    for x0 in starts:
        res = minimize(seq_nll, x0, args=(sequences,), method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    L0, T, G, S = [round(float(v), 5) for v in best_res.x]
    return {"L0": L0, "T": T, "G": G, "S": S, "train_nll": round(float(best_res.fun), 5)}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    train_df = pd.read_csv(os.path.join(MANIFEST_DIR, "train.csv"))

    # Group into (user_id, skill_id) chronological sequences
    by_skill = defaultdict(list)
    all_seqs = []
    for (_, skill), grp in train_df.groupby(["user_id", "skill_id"], sort=False):
        seq = grp["correct"].tolist()
        all_seqs.append(seq)
        by_skill[skill].append(seq)

    # Subsample up to 8,000 sequences deterministically for fast global MLE
    rng = np.random.default_rng(20261127)
    if len(all_seqs) > 8000:
        idxs = rng.choice(len(all_seqs), size=8000, replace=False)
        fit_seqs = [all_seqs[i] for i in idxs]
    else:
        fit_seqs = all_seqs

    global_params = fit_bkt_sequences(fit_seqs)
    print("Fitted global BKT:", global_params, flush=True)

    # Skill-specific BKT for skills with >= 200 training interactions
    skill_params = {}
    skill_support = {}
    for skill, seqs in sorted(by_skill.items()):
        n_obs = sum(len(s) for s in seqs)
        skill_support[skill] = n_obs
        if n_obs >= 200:
            sub = seqs[:1500]
            sp = fit_bkt_sequences(sub, starts=[[global_params["L0"], global_params["T"], global_params["G"], global_params["S"]]])
            if sp["G"] + sp["S"] < 0.90:
                skill_params[skill] = sp

    out = {
        "production_bkt": {"L0": 0.1, "T": 0.1, "G": 0.25, "S": 0.1},
        "fitted_global_bkt": global_params,
        "min_skill_support": 200,
        "num_fitted_skills": len(skill_params),
        "total_train_skills": len(by_skill),
        "skill_specific_bkt": skill_params,
        "fit_elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(OUT_DIR, "bkt_parameters.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Fitted {len(skill_params)}/{len(by_skill)} skills in {out['fit_elapsed_sec']}s")


if __name__ == "__main__":
    main()
