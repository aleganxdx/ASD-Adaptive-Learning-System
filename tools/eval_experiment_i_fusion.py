import csv
import json
import os
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from multimodal import canonical_unavailable, fuse_canonical_emotions, fuse_emotion

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP_DIR = os.path.join(PROJECT_ROOT, "model", "experiment_i")
PER_STRAT_DIR = os.path.join(EXP_DIR, "per_strategy_results")
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]
EMO_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}
SEED = 20261127


def load_cached(csv_path: str) -> list[dict]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def row_to_face_obs(r: dict, temp: float = 1.0) -> dict:
    if str(r["face_available"]).lower() != "true":
        return canonical_unavailable(model_id="f2", reason="no_face_detected", timestamp=1000.0)
    raw = np.array([float(r[f"face_prob_{e}"]) for e in EMOTIONS], dtype=np.float64)
    if temp != 1.0:
        logp = np.log(np.clip(raw, 1e-12, 1.0)) / temp
        exp_p = np.exp(logp - np.max(logp))
        raw = exp_p / np.sum(exp_p)
    raw = raw / np.sum(raw)
    best_i = int(np.argmax(raw))
    return {
        "probabilities": {EMOTIONS[i]: float(raw[i]) for i in range(4)},
        "predicted_emotion": EMOTIONS[best_i],
        "confidence": float(raw[best_i]),
        "available": True,
        "signal_quality": float(r["face_signal_quality"]),
        "timestamp": 1000.0,
        "model_id": "f2_joint_fer_kdef_75_25",
        "is_fallback": False,
    }


def row_to_voice_obs(r: dict, temp: float = 1.0) -> dict:
    if str(r["voice_available"]).lower() != "true":
        return canonical_unavailable(model_id="h3", reason="voice_unavailable", timestamp=1000.0)
    if temp != 1.0:
        logits = np.array([float(r[f"voice_logit_{e}"]) for e in EMOTIONS], dtype=np.float64) / temp
        exp_l = np.exp(logits - np.max(logits))
        raw = exp_l / np.sum(exp_l)
    else:
        raw = np.array([float(r[f"voice_prob_{e}"]) for e in EMOTIONS], dtype=np.float64)
        raw = raw / np.sum(raw)
    best_i = int(np.argmax(raw))
    return {
        "probabilities": {EMOTIONS[i]: float(raw[i]) for i in range(4)},
        "predicted_emotion": EMOTIONS[best_i],
        "confidence": float(raw[best_i]),
        "available": True,
        "signal_quality": float(r["voice_signal_quality"]),
        "timestamp": 1000.0,
        "model_id": "h3_wav2vec2_joint_crema_ravdess",
        "is_fallback": False,
    }


def fit_temperature(logits_or_probs: np.ndarray, y_true: np.ndarray, is_logits: bool) -> float:
    def nll_fn(t):
        if t <= 0.05:
            return 1e9
        if is_logits:
            scaled = logits_or_probs / t
        else:
            scaled = np.log(np.clip(logits_or_probs, 1e-12, 1.0)) / t
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll_fn, bounds=(0.2, 5.0), method="bounded")
    return round(float(res.x), 4)


def calibration_metrics(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        if np.any(mask):
            b_acc = float(np.mean(accs[mask]))
            b_conf = float(np.mean(confs[mask]))
            ece += (np.sum(mask) / len(y_true)) * abs(b_acc - b_conf)
            bin_stats.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": int(np.sum(mask)), "acc": round(b_acc, 4), "conf": round(b_conf, 4)})
    one_hot = np.eye(4)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0))))
    return round(float(ece), 4), round(brier, 4), round(nll, 4), bin_stats


def eval_strategy(rows: list[dict], strategy_name: str, fn, temp_face: float = 1.0, temp_voice: float = 1.0):
    y_true, y_pred, probs_list, speakers = [], [], [], []
    e2e_correct = 0
    lat_ms = []
    for r in rows:
        f_obs = row_to_face_obs(r, temp=temp_face)
        v_obs = row_to_voice_obs(r, temp=temp_voice)
        t0 = time.perf_counter()
        out = fn(f_obs, v_obs)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        gt = EMO_TO_ID[r["ground_truth_emotion"]]
        if out["available"] and out["predicted_emotion"] in EMO_TO_ID:
            pr = EMO_TO_ID[out["predicted_emotion"]]
            pvec = np.array([out["probabilities"][e] for e in EMOTIONS], dtype=np.float64)
            y_true.append(gt)
            y_pred.append(pr)
            probs_list.append(pvec)
            speakers.append(r["speaker_id"])
            if pr == gt:
                e2e_correct += 1

    n_total = len(rows)
    n_cov = len(y_true)
    coverage = n_cov / float(n_total) if n_total > 0 else 0.0
    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    probs_arr = np.vstack(probs_list)

    acc = float(accuracy_score(y_t, y_p))
    bacc = float(balanced_accuracy_score(y_t, y_p))
    mf1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    wf1 = float(f1_score(y_t, y_p, average="weighted", zero_division=0))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(y_t, y_p, labels=[0, 1, 2, 3], zero_division=0)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2, 3])
    ece, brier, nll, bin_stats = calibration_metrics(probs_arr, y_t)

    per_class = {
        EMOTIONS[i]: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i in range(4)
    }

    return {
        "strategy": strategy_name,
        "total_recordings": n_total,
        "covered_recordings": n_cov,
        "coverage": round(coverage, 4),
        "e2e_accuracy": round(e2e_correct / float(n_total), 4),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bacc, 4),
        "macro_f1": round(mf1, 4),
        "weighted_f1": round(wf1, 4),
        "ece": ece,
        "brier": brier,
        "nll": nll,
        "mean_fusion_latency_ms": round(float(np.mean(lat_ms)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "reliability_bins": bin_stats,
        "_y_true": y_t,
        "_y_pred": y_p,
        "_speakers": speakers,
    }


def speaker_cluster_bootstrap(y_true, y_pred, speakers, ref_face_pred=None, ref_voice_pred=None, n_boot=2000):
    rng = np.random.default_rng(SEED)
    by_spk = defaultdict(list)
    for i, spk in enumerate(speakers):
        by_spk[spk].append(i)
    spk_list = sorted(by_spk.keys())

    accs, mf1s, baccs, df_accs, dv_accs = [], [], [], [], []
    for _ in range(n_boot):
        sampled = rng.choice(spk_list, size=len(spk_list), replace=True)
        idxs = [i for s in sampled for i in by_spk[s]]
        yt = y_true[idxs]
        yp = y_pred[idxs]
        a = accuracy_score(yt, yp)
        accs.append(a)
        mf1s.append(f1_score(yt, yp, average="macro", zero_division=0))
        baccs.append(balanced_accuracy_score(yt, yp))
        if ref_face_pred is not None:
            df_accs.append(a - accuracy_score(yt, ref_face_pred[idxs]))
        if ref_voice_pred is not None:
            dv_accs.append(a - accuracy_score(yt, ref_voice_pred[idxs]))

    out = {
        "n_speakers": len(spk_list),
        "n_boot": n_boot,
        "accuracy_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "macro_f1_ci95": [round(float(np.percentile(mf1s, 2.5)), 4), round(float(np.percentile(mf1s, 97.5)), 4)],
        "balanced_acc_ci95": [round(float(np.percentile(baccs, 2.5)), 4), round(float(np.percentile(baccs, 97.5)), 4)],
    }
    if df_accs:
        out["gain_over_face_ci95"] = [round(float(np.percentile(df_accs, 2.5)), 4), round(float(np.percentile(df_accs, 97.5)), 4)]
    if dv_accs:
        out["gain_over_voice_ci95"] = [round(float(np.percentile(dv_accs, 2.5)), 4), round(float(np.percentile(dv_accs, 97.5)), 4)]
    return out


def plot_cm(cm: np.ndarray, title: str, out_path: str):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(4), yticks=np.arange(4), xticklabels=EMOTIONS, yticklabels=EMOTIONS, title=title, ylabel="True", xlabel="Predicted")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(PER_STRAT_DIR, exist_ok=True)
    val_rows = load_cached(os.path.join(EXP_DIR, "validation_predictions.csv"))
    dev_rows = load_cached(os.path.join(EXP_DIR, "development_eval_predictions.csv"))

    # Complete-pair subsets
    val_complete = [r for r in val_rows if str(r["face_available"]).lower() == "true" and str(r["voice_available"]).lower() == "true"]
    dev_complete = [r for r in dev_rows if str(r["face_available"]).lower() == "true" and str(r["voice_available"]).lower() == "true"]

    # Validation calibration & parameter fitting (NEVER touch dev_rows)
    val_f_probs = np.array([[float(r[f"face_prob_{e}"]) for e in EMOTIONS] for r in val_complete], dtype=np.float64)
    val_v_logits = np.array([[float(r[f"voice_logit_{e}"]) for e in EMOTIONS] for r in val_complete], dtype=np.float64)
    val_y = np.array([EMO_TO_ID[r["ground_truth_emotion"]] for r in val_complete])

    t_face = fit_temperature(val_f_probs, val_y, is_logits=False)
    t_voice = fit_temperature(val_v_logits, val_y, is_logits=True)

    f_val_eval = eval_strategy(val_complete, "val_face", lambda f, v: fuse_canonical_emotions(f, v, strategy="facial_only", now_ts=1000.0))
    v_val_eval = eval_strategy(val_complete, "val_voice", lambda f, v: fuse_canonical_emotions(f, v, strategy="voice_only", now_ts=1000.0))
    rel_weights = {"face": f_val_eval["macro_f1"], "voice": v_val_eval["macro_f1"]}

    grid_results = []
    best_w, best_val_f1 = 0.5, -1.0
    for w in [round(0.1 * i, 1) for i in range(11)]:
        res = eval_strategy(val_complete, f"static_{w}", lambda f, v, w=w: fuse_canonical_emotions(f, v, strategy="static_weighted", static_face_weight=w, now_ts=1000.0))
        grid_results.append({"face_weight": w, "val_acc": res["accuracy"], "val_macro_f1": res["macro_f1"]})
        if res["macro_f1"] > best_val_f1:
            best_val_f1 = res["macro_f1"]
            best_w = w

    fusion_cfg = {
        "frozen_from_validation": True,
        "validation_total": len(val_rows),
        "validation_complete_pairs": len(val_complete),
        "reliability_weights": rel_weights,
        "best_static_face_weight": best_w,
        "static_grid": grid_results,
        "temperature_scaling": {"face_logprob_T": t_face, "voice_logit_T": t_voice},
    }
    with open(os.path.join(EXP_DIR, "fusion_config.json"), "w", encoding="utf-8") as f:
        json.dump(fusion_cfg, f, indent=2)

    strategies = [
        ("I1_facial_only_f2", lambda f, v: fuse_canonical_emotions(f, v, strategy="facial_only", now_ts=1000.0)),
        ("I2_voice_only_h3", lambda f, v: fuse_canonical_emotions(f, v, strategy="voice_only", now_ts=1000.0)),
        ("I3_fusion_equal_weight", lambda f, v: fuse_canonical_emotions(f, v, strategy="equal_weight", now_ts=1000.0)),
        ("I4_fusion_confidence_weighted", lambda f, v: fuse_canonical_emotions(f, v, strategy="confidence_weighted", now_ts=1000.0)),
        ("I5_fusion_quality_reliability", lambda f, v: fuse_canonical_emotions(f, v, strategy="quality_reliability", reliability_weights=rel_weights, now_ts=1000.0)),
        ("I6_fusion_validation_optimised", lambda f, v: fuse_canonical_emotions(f, v, strategy="static_weighted", static_face_weight=best_w, now_ts=1000.0)),
    ]

    # Evaluate on both complete-pair and end-to-end dev_eval
    comp_results = {}
    e2e_results = {}
    stat_comp = {}
    calib_results = {}

    for name, fn in strategies:
        c_res = eval_strategy(dev_complete, name, fn)
        e_res = eval_strategy(dev_rows, name, fn)
        comp_results[name] = c_res
        e2e_results[name] = e_res
        plot_cm(np.array(c_res["confusion_matrix"]), f"{name} (Complete Pairs)", os.path.join(PER_STRAT_DIR, f"{name}_cm.png"))

        # Calibrated version using validation T_face, T_voice
        cal_res = eval_strategy(dev_complete, f"{name}_calibrated", fn, temp_face=t_face, temp_voice=t_voice)
        calib_results[name] = {
            "uncalibrated": {"ece": c_res["ece"], "brier": c_res["brier"], "nll": c_res["nll"], "accuracy": c_res["accuracy"]},
            "calibrated": {"ece": cal_res["ece"], "brier": cal_res["brier"], "nll": cal_res["nll"], "accuracy": cal_res["accuracy"]},
        }

    # Existing production fuse_emotion() on dev_complete
    prod_y_t, prod_y_p = [], []
    for r in dev_complete:
        fe = r["face_pred"]
        fc = float(r["face_confidence"])
        ve = r["voice_pred"]
        vc = float(r["voice_confidence"])
        pred_lbl = fuse_emotion(fe, fc, ve, vc)
        prod_y_t.append(EMO_TO_ID[r["ground_truth_emotion"]])
        prod_y_p.append(EMO_TO_ID[pred_lbl])
    prod_acc = round(float(accuracy_score(prod_y_t, prod_y_p)), 4)
    prod_mf1 = round(float(f1_score(prod_y_t, prod_y_p, average="macro", zero_division=0)), 4)
    prod_bacc = round(float(balanced_accuracy_score(prod_y_t, prod_y_p)), 4)

    # Complementarity & oracle analysis on dev_complete
    f_yt = comp_results["I1_facial_only_f2"]["_y_true"]
    f_yp = comp_results["I1_facial_only_f2"]["_y_pred"]
    v_yp = comp_results["I2_voice_only_h3"]["_y_pred"]
    both_ok = int(np.sum((f_yp == f_yt) & (v_yp == f_yt)))
    f_only = int(np.sum((f_yp == f_yt) & (v_yp != f_yt)))
    v_only = int(np.sum((f_yp != f_yt) & (v_yp == f_yt)))
    both_bad = int(np.sum((f_yp != f_yt) & (v_yp != f_yt)))
    agree = int(np.sum(f_yp == v_yp))
    disagree_mask = f_yp != v_yp

    complementarity = {
        "complete_pairs": len(dev_complete),
        "both_correct": both_ok,
        "face_only_correct": f_only,
        "voice_only_correct": v_only,
        "both_incorrect": both_bad,
        "agreement_rate": round(agree / len(dev_complete), 4),
        "disagreement_rate": round(float(np.sum(disagree_mask)) / len(dev_complete), 4),
        "oracle_upper_bound_diagnostic": round((both_ok + f_only + v_only) / len(dev_complete), 4),
        "disagreement_accuracy": {
            name: round(float(accuracy_score(f_yt[disagree_mask], comp_results[name]["_y_pred"][disagree_mask])), 4)
            for name, _ in strategies
        },
    }

    # Speaker-cluster bootstrap (2,000 resamples)
    for name, _ in strategies:
        r = comp_results[name]
        stat_comp[name] = speaker_cluster_bootstrap(
            r["_y_true"], r["_y_pred"], r["_speakers"],
            ref_face_pred=f_yp, ref_voice_pred=v_yp, n_boot=2000
        )

    # Save summary & comparison table
    table_rows = []
    for name, _ in strategies:
        c = comp_results[name]
        e = e2e_results[name]
        table_rows.append({
            "strategy": name,
            "complete_acc": c["accuracy"],
            "complete_macro_f1": c["macro_f1"],
            "complete_balanced_acc": c["balanced_accuracy"],
            "ece": c["ece"],
            "brier": c["brier"],
            "e2e_acc": e["e2e_acc" if "e2e_acc" in e else "e2e_accuracy"],
            "coverage": e["coverage"],
            "fusion_latency_ms": c["mean_fusion_latency_ms"],
        })
        # Clean private numpy arrays before JSON dump
        for d in (c, e):
            d.pop("_y_true", None)
            d.pop("_y_pred", None)
            d.pop("_speakers", None)

    table_rows.append({
        "strategy": "existing_production_fusion",
        "complete_acc": prod_acc,
        "complete_macro_f1": prod_mf1,
        "complete_balanced_acc": prod_bacc,
        "ece": None,
        "brier": None,
        "e2e_acc": None,
        "coverage": round(len(dev_complete) / len(dev_rows), 4),
        "fusion_latency_ms": 0.0,
    })

    with open(os.path.join(EXP_DIR, "experiment_i_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        w.writerows(table_rows)

    summary = {
        "fusion_config": fusion_cfg,
        "complete_pair_results": comp_results,
        "end_to_end_results": e2e_results,
        "existing_production_fusion": {"accuracy": prod_acc, "macro_f1": prod_mf1, "balanced_accuracy": prod_bacc},
        "complementarity": complementarity,
    }
    with open(os.path.join(EXP_DIR, "experiment_i_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(EXP_DIR, "statistical_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(stat_comp, f, indent=2)
    with open(os.path.join(EXP_DIR, "calibration_results.json"), "w", encoding="utf-8") as f:
        json.dump(calib_results, f, indent=2)

    print("Saved Experiment I evaluation artifacts.")
    print(json.dumps(table_rows, indent=2))
    print("Complementarity:", json.dumps(complementarity, indent=2))


if __name__ == "__main__":
    main()
