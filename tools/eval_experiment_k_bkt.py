import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, log_loss, roc_auc_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "knowledge_tracing", "manifests")
OUT_DIR = os.path.join(PROJECT_ROOT, "model", "experiment_k")
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
SEED = 20261127


def compute_ece(probs, y_true, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi) if i == 0 else (probs > lo) & (probs <= hi)
        if np.any(m):
            ece += (np.sum(m) / len(y_true)) * abs(float(np.mean(y_true[m])) - float(np.mean(probs[m])))
    return round(float(ece), 4)


def eval_preds(y_true, probs):
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "auroc": round(float(roc_auc_score(y_true, probs)), 4),
        "auprc": round(float(average_precision_score(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, probs)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "ece": compute_ece(probs, y_true),
    }


def predict_bkt_df(df, global_p, skill_p=None):
    preds = np.zeros(len(df), dtype=np.float64)
    mastery = {}
    for idx, row in enumerate(df.itertuples(index=False)):
        key = (row.user_id, row.skill_id)
        p = skill_p.get(row.skill_id, global_p) if skill_p else global_p
        L = mastery.get(key, p["L0"])
        p_c = L * (1.0 - p["S"]) + (1.0 - L) * p["G"]
        preds[idx] = p_c
        if row.correct == 1:
            post = (L * (1.0 - p["S"])) / max(1e-9, p_c)
        else:
            post = (L * p["S"]) / max(1e-9, 1.0 - p_c)
        mastery[key] = max(0.01, min(0.99, post + (1.0 - post) * p["T"]))
    return preds


def student_bootstrap(y_true, probs_dict, users, n_boot=2000):
    rng = np.random.default_rng(SEED)
    by_u = defaultdict(list)
    for i, u in enumerate(users):
        by_u[u].append(i)
    u_list = sorted(by_u.keys())
    out = {}
    for name, probs in probs_dict.items():
        aucs, lls = [], []
        for _ in range(n_boot):
            samp = rng.choice(u_list, size=len(u_list), replace=True)
            idxs = [i for u in samp for i in by_u[u]]
            yt = y_true[idxs]
            pr = probs[idxs]
            if len(np.unique(yt)) == 2:
                aucs.append(roc_auc_score(yt, pr))
            lls.append(log_loss(yt, pr))
        out[name] = {
            "n_students": len(u_list),
            "n_boot": n_boot,
            "auroc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
            "log_loss_ci95": [round(float(np.percentile(lls, 2.5)), 4), round(float(np.percentile(lls, 97.5)), 4)],
        }
    return out


def plot_trajectories(out_path):
    L0, T, G, S = 0.1, 0.1, 0.25, 0.1
    seqs = {
        "All Correct": [1] * 12,
        "All Incorrect": [0] * 12,
        "Alternating": [1, 0] * 6,
        "Incorrect -> Correct": [0] * 5 + [1] * 7,
        "Correct -> Incorrect": [1] * 5 + [0] * 7,
    }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, seq in seqs.items():
        L = L0
        traj = [L]
        for y in seq:
            p_c = L * (1.0 - S) + (1.0 - L) * G
            post = (L * (1.0 - S)) / p_c if y == 1 else (L * S) / (1.0 - p_c)
            L = max(0.01, min(0.99, post + (1.0 - post) * T))
            traj.append(L)
        ax.plot(range(len(traj)), traj, marker="o", label=label)
    ax.set_title("Synthetic BKT Mastery Trajectories (Mathematical Demonstration)")
    ax.set_xlabel("Opportunity")
    ax.set_ylabel("Estimated Mastery P(L)")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    train_df = pd.read_csv(os.path.join(MANIFEST_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(MANIFEST_DIR, "test.csv"))
    params = json.load(open(os.path.join(OUT_DIR, "bkt_parameters.json"), encoding="utf-8"))

    global_rate = float(train_df["correct"].mean())
    skill_rates = train_df.groupby("skill_id")["correct"].mean().to_dict()

    y_test = test_df["correct"].to_numpy()
    p_bkt0 = np.full(len(test_df), global_rate)
    p_bkt1 = test_df["skill_id"].map(lambda s: skill_rates.get(s, global_rate)).to_numpy()

    # K-BKT2: Historical student performance (smoothed with global_rate prior, alpha=2)
    p_bkt2 = np.zeros(len(test_df))
    stu_hist = {}
    for idx, row in enumerate(test_df.itertuples(index=False)):
        c_ok, c_tot = stu_hist.get(row.user_id, (0, 0))
        p_bkt2[idx] = (c_ok + 2.0 * global_rate) / (c_tot + 2.0)
        stu_hist[row.user_id] = (c_ok + int(row.correct), c_tot + 1)

    p_bkt3 = predict_bkt_df(test_df, params["production_bkt"])
    p_bkt4 = predict_bkt_df(test_df, params["fitted_global_bkt"])
    p_bkt5 = predict_bkt_df(test_df, params["fitted_global_bkt"], params["skill_specific_bkt"])

    # Optional K-BKT6: Lightweight PFA (prior correct, prior incorrect, skill mean)
    def build_pfa_features(df_in):
        prev_c, prev_w = np.zeros(len(df_in)), np.zeros(len(df_in))
        sk_r = np.zeros(len(df_in))
        hist = {}
        for idx, row in enumerate(df_in.itertuples(index=False)):
            key = (row.user_id, row.skill_id)
            c, w = hist.get(key, (0, 0))
            prev_c[idx] = np.log1p(c)
            prev_w[idx] = np.log1p(w)
            sk_r[idx] = skill_rates.get(row.skill_id, global_rate)
            hist[key] = (c + int(row.correct), w + (1 - int(row.correct)))
        return np.column_stack([sk_r, prev_c, prev_w])

    X_tr = build_pfa_features(train_df)
    X_te = build_pfa_features(test_df)
    pfa = LogisticRegression(max_iter=200)
    pfa.fit(X_tr, train_df["correct"].to_numpy())
    p_bkt6 = pfa.predict_proba(X_te)[:, 1]

    models = {
        "K-BKT0_global_rate": p_bkt0,
        "K-BKT1_skill_rate": p_bkt1,
        "K-BKT2_student_history": p_bkt2,
        "K-BKT3_production_bkt": p_bkt3,
        "K-BKT4_fitted_global_bkt": p_bkt4,
        "K-BKT5_skill_specific_bkt": p_bkt5,
        "K-BKT6_pfa_logistic": p_bkt6,
    }

    results = {name: eval_preds(y_test, pr) for name, pr in models.items()}
    boot = student_bootstrap(y_test, models, test_df["user_id"].to_numpy(), n_boot=500)

    with open(os.path.join(OUT_DIR, "bkt_test_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUT_DIR, "bkt_statistical_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(boot, f, indent=2)

    plot_trajectories(os.path.join(PLOTS_DIR, "bkt_mastery_trajectories.png"))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
