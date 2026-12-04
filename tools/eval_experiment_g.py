"""Experiment G: Zero-shot external evaluation on frozen JAFFE 4-class manifest.

Evaluates frozen checkpoints without modifying any weights:
  - Production CNN (emotion_model.h5)
  - residual_cnn_sad_boost
  - D2: residual_cnn_l2
  - E1: kdef_residual_cnn_ft
  - F1: joint_fer_kdef_natural
  - F2: joint_fer_kdef_75_25
  - F3: joint_fer_kdef_50_50

Protocols:
  - G3-A: Standardised DNN-cropped face -> BGR resize (48,48) -> Gray -> [0,1]
  - G3-B: Raw image -> Haar cascade (camera.py params) -> preprocess_face() -> predict

Includes:
  - Per-class P/R/F1, confusion matrices, prediction CSVs
  - 10-bin ECE, multiclass Brier score, confidence-threshold coverage/accuracy
  - Subject-level cluster bootstrap 95% CIs (2,000 resamples over 10 subjects)
  - Paired cluster bootstrap differences & McNemar's test (F2/F3 vs Prod, D2, E1)
  - Pre- and post-evaluation SHA-256 verification of all checkpoints.
"""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from scipy.stats import binomtest
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

SEED = 20261125
N_BOOT = 2000
ROOT = Path(__file__).resolve().parents[1]
MANIFEST_CSV = ROOT / "dataset" / "jaffe_eval" / "evaluation_manifest.csv"
OUT_DIR = ROOT / "model" / "experiment_g"
PER_MODEL_DIR = OUT_DIR / "per_model_results"
CLASSES = ["angry", "happy", "neutral", "sad"]

MODELS = [
    ("Production CNN", ROOT / "model" / "emotion_model.h5"),
    ("residual_cnn_sad_boost", ROOT / "model" / "experiment_residual_cnn_sad_boost" / "residual_cnn_sad_boost_best.h5"),
    ("D2: residual_cnn_l2", ROOT / "model" / "experiment_residual_cnn_l2" / "residual_cnn_l2_best.h5"),
    ("E1: kdef_residual_cnn_ft", ROOT / "model" / "experiment_e_kdef" / "kdef_residual_cnn_ft_best.h5"),
    ("F1: joint_fer_kdef_natural", ROOT / "model" / "experiment_f" / "joint_fer_kdef_natural" / "best_model.h5"),
    ("F2: joint_fer_kdef_75_25", ROOT / "model" / "experiment_f" / "joint_fer_kdef_75_25" / "best_model.h5"),
    ("F3: joint_fer_kdef_50_50", ROOT / "model" / "experiment_f" / "joint_fer_kdef_50_50" / "best_model.h5"),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preprocess_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Exact match to backend/emotion_engine.py preprocess_face() for (48,48,1)."""
    face = cv2.resize(img_bgr, (48, 48))
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return (gray.astype("float32") / 255.0).reshape(48, 48, 1)


def compute_ece_and_brier(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(np.mean(correct[mask]) - np.mean(confs[mask]))

    y_onehot = np.eye(4)[y_true]
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))
    return round(float(ece), 4), round(brier, 4)


def confidence_thresholds(probs: np.ndarray, y_true: np.ndarray):
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    out = {}
    for th in (0.40, 0.50, 0.60, 0.70, 0.80):
        mask = confs >= th
        cov = float(np.mean(mask))
        acc = float(np.mean(preds[mask] == y_true[mask])) if np.any(mask) else None
        out[f"{th:.2f}"] = {
            "coverage": round(cov, 4),
            "n_retained": int(np.sum(mask)),
            "accuracy": round(acc, 4) if acc is not None else None,
        }
    return out


def cluster_bootstrap_ci(y_true, y_pred, subjects, n_boot=N_BOOT, seed=SEED):
    """Subject-level cluster bootstrap 95% CIs (resampling 10 subjects with replacement)."""
    rng = np.random.default_rng(seed)
    unique_subjs = sorted(set(subjects))
    subj_indices = {s: np.where(subjects == s)[0] for s in unique_subjs}

    accs, f1s, bals = [], [], []
    for _ in range(n_boot):
        sampled = rng.choice(unique_subjs, size=len(unique_subjs), replace=True)
        idx = np.concatenate([subj_indices[s] for s in sampled])
        yt, yp = y_true[idx], y_pred[idx]
        accs.append(float(np.mean(yt == yp)))
        _, _, f1, _ = precision_recall_fscore_support(yt, yp, labels=range(4), zero_division=0)
        f1s.append(float(np.mean(f1)))
        bals.append(float(balanced_accuracy_score(yt, yp)))

    def _ci(arr):
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {"acc_ci95": _ci(accs), "macro_f1_ci95": _ci(f1s), "bal_acc_ci95": _ci(bals)}


def paired_comparison(y_true, pred_a, pred_b, subjects, n_boot=N_BOOT, seed=SEED):
    """Paired subject-level bootstrap CIs (A - B) + McNemar exact test."""
    rng = np.random.default_rng(seed)
    unique_subjs = sorted(set(subjects))
    subj_indices = {s: np.where(subjects == s)[0] for s in unique_subjs}

    d_acc, d_f1 = [], []
    for _ in range(n_boot):
        sampled = rng.choice(unique_subjs, size=len(unique_subjs), replace=True)
        idx = np.concatenate([subj_indices[s] for s in sampled])
        yt, pa, pb = y_true[idx], pred_a[idx], pred_b[idx]
        d_acc.append(float(np.mean(pa == yt) - np.mean(pb == yt)))
        _, _, f1a, _ = precision_recall_fscore_support(yt, pa, labels=range(4), zero_division=0)
        _, _, f1b, _ = precision_recall_fscore_support(yt, pb, labels=range(4), zero_division=0)
        d_f1.append(float(np.mean(f1a) - np.mean(f1b)))

    ca = pred_a == y_true
    cb = pred_b == y_true
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    mcnemar_p = float(binomtest(min(n10, n01), n=n10 + n01, p=0.5).pvalue) if (n10 + n01) > 0 else 1.0

    return {
        "acc_diff_mean": round(float(np.mean(pred_a == y_true) - np.mean(pred_b == y_true)), 4),
        "acc_diff_ci95": [round(float(np.percentile(d_acc, 2.5)), 4), round(float(np.percentile(d_acc, 97.5)), 4)],
        "f1_diff_ci95": [round(float(np.percentile(d_f1, 2.5)), 4), round(float(np.percentile(d_f1, 97.5)), 4)],
        "mcnemar_a_right_b_wrong": n10,
        "mcnemar_a_wrong_b_right": n01,
        "mcnemar_p_value": round(mcnemar_p, 4),
    }


def save_cm(cm, acc, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=11)
    ax.set_yticklabels(CLASSES, fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title}\nAcc: {acc*100:.1f}%")
    thresh = cm.max() / 2.0
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(path), dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))

    y_true = np.array([int(r["label_index"]) for r in manifest], dtype="int32")
    subjects = np.array([r["subject_id"] for r in manifest])

    # Load G3-A inputs (DNN-cropped face)
    X_g3a = np.array([preprocess_bgr(cv2.imread(r["dnn_crop_path"])) for r in manifest], dtype="float32")

    # Load G3-B inputs (Production Haar detector on raw 256x256 image)
    haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    X_g3b_list = []
    haar_ok_mask = []
    for r in manifest:
        raw = cv2.imread(r["raw_path"])
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        faces = haar.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=4, minSize=(30, 30))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            X_g3b_list.append(preprocess_bgr(raw[y : y + h, x : x + w]))
            haar_ok_mask.append(True)
        else:
            X_g3b_list.append(np.zeros((48, 48, 1), dtype="float32"))
            haar_ok_mask.append(False)
    X_g3b = np.array(X_g3b_list, dtype="float32")
    haar_ok_mask = np.array(haar_ok_mask, dtype=bool)
    det_rate = float(np.mean(haar_ok_mask))
    print(f"JAFFE n={len(y_true)} | G3-B Haar detection success: {np.sum(haar_ok_mask)}/{len(y_true)} ({det_rate*100:.2f}%)")

    pre_hashes = {name: sha256_file(p) for name, p in MODELS}
    all_results = []
    preds_g3a_map = {}

    for name, ckpt in MODELS:
        slug = name.lower().replace(":", "").replace(" ", "_")
        mdir = PER_MODEL_DIR / slug
        mdir.mkdir(parents=True, exist_ok=True)
        model = tf.keras.models.load_model(str(ckpt), compile=False)

        # G3-A
        probs_a = model.predict(X_g3a, batch_size=64, verbose=0)
        preds_a = np.argmax(probs_a, axis=1)
        preds_g3a_map[name] = preds_a

        acc_a = float(np.mean(preds_a == y_true))
        bal_a = float(balanced_accuracy_score(y_true, preds_a))
        prec_a, rec_a, f1_a, sup_a = precision_recall_fscore_support(y_true, preds_a, labels=range(4), zero_division=0)
        wf1_a = float(np.average(f1_a, weights=sup_a))
        cm_a = confusion_matrix(y_true, preds_a, labels=range(4))
        ece_a, brier_a = compute_ece_and_brier(probs_a, y_true)
        cis_a = cluster_bootstrap_ci(y_true, preds_a, subjects)
        thresh_a = confidence_thresholds(probs_a, y_true)

        save_cm(cm_a, acc_a, mdir / "jaffe_g3a_confusion_matrix.png", f"{name} — JAFFE G3-A")
        rep_a = classification_report(y_true, preds_a, target_names=CLASSES, digits=4, zero_division=0)
        (mdir / "jaffe_g3a_classification_report.txt").write_text(
            f"{name} — JAFFE G3-A (n={len(y_true)}, 10 subjects)\nAcc={acc_a*100:.2f}% | BalAcc={bal_a*100:.2f}% | Macro-F1={np.mean(f1_a):.4f}\n\n{rep_a}\nCM:\n{np.array2string(cm_a)}\n",
            encoding="utf-8",
        )

        with open(mdir / "jaffe_g3a_predictions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "sample_id", "subject_id", "true_label", "predicted_label", "correct",
                "confidence", "angry_prob", "happy_prob", "neutral_prob", "sad_prob", "status",
            ])
            w.writeheader()
            for r, yt, yp, pr in zip(manifest, y_true, preds_a, probs_a):
                w.writerow({
                    "sample_id": r["sample_id"], "subject_id": r["subject_id"],
                    "true_label": CLASSES[int(yt)], "predicted_label": CLASSES[int(yp)],
                    "correct": int(yt) == int(yp), "confidence": round(float(np.max(pr)), 6),
                    "angry_prob": round(float(pr[0]), 6), "happy_prob": round(float(pr[1]), 6),
                    "neutral_prob": round(float(pr[2]), 6), "sad_prob": round(float(pr[3]), 6),
                    "status": "ok",
                })

        # G3-B (Production Haar detector)
        probs_b = model.predict(X_g3b, batch_size=64, verbose=0)
        preds_b = np.argmax(probs_b, axis=1)
        cond_acc_b = float(np.mean(preds_b[haar_ok_mask] == y_true[haar_ok_mask]))
        e2e_correct_b = int(np.sum((preds_b == y_true) & haar_ok_mask))
        e2e_acc_b = float(e2e_correct_b / len(y_true))

        res = {
            "model": name,
            "checkpoint": str(ckpt),
            "sha256": pre_hashes[name],
            "g3a_aligned_dnn": {
                "samples": int(len(y_true)),
                "correct": int(np.sum(preds_a == y_true)),
                "incorrect": int(np.sum(preds_a != y_true)),
                "accuracy": round(acc_a, 4),
                "balanced_accuracy": round(bal_a, 4),
                "macro_precision": round(float(np.mean(prec_a)), 4),
                "macro_recall": round(float(np.mean(rec_a)), 4),
                "macro_f1": round(float(np.mean(f1_a)), 4),
                "weighted_f1": round(wf1_a, 4),
                "ece_10bin": ece_a,
                "brier_score": brier_a,
                "cluster_bootstrap_95ci": cis_a,
                "confidence_thresholds": thresh_a,
                "per_class": {
                    cn: {"precision": round(float(prec_a[i]), 4), "recall": round(float(rec_a[i]), 4),
                         "f1": round(float(f1_a[i]), 4), "support": int(sup_a[i])}
                    for i, cn in enumerate(CLASSES)
                },
            },
            "g3b_production_haar": {
                "eligible_samples": int(len(y_true)),
                "detected_samples": int(np.sum(haar_ok_mask)),
                "failed_detections": int(np.sum(~haar_ok_mask)),
                "detection_rate": round(det_rate, 4),
                "conditional_accuracy": round(cond_acc_b, 4),
                "end_to_end_correct": e2e_correct_b,
                "end_to_end_accuracy": round(e2e_acc_b, 4),
            },
        }
        all_results.append(res)
        print(f"  {name}: G3-A Acc={acc_a*100:.2f}% F1={np.mean(f1_a):.4f} ECE={ece_a} | G3-B E2E={e2e_acc_b*100:.2f}%")

    # Verify post-evaluation SHA-256 unchanged
    for name, p in MODELS:
        assert sha256_file(p) == pre_hashes[name], f"Checkpoint modified: {name}"

    # Paired comparisons (F2 and F3 vs Production CNN, D2, E1)
    stat_comp = {}
    for cand in ("F2: joint_fer_kdef_75_25", "F3: joint_fer_kdef_50_50"):
        stat_comp[cand] = {}
        for ref in ("Production CNN", "D2: residual_cnn_l2", "E1: kdef_residual_cnn_ft"):
            stat_comp[cand][f"vs_{ref}"] = paired_comparison(
                y_true, preds_g3a_map[cand], preds_g3a_map[ref], subjects
            )

    (OUT_DIR / "statistical_comparison.json").write_text(json.dumps(stat_comp, indent=2), encoding="utf-8")
    (OUT_DIR / "experiment_g_jaffe_summary.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (OUT_DIR / "evaluation_config.json").write_text(
        json.dumps({"seed": SEED, "n_bootstrap": N_BOOT, "manifest": str(MANIFEST_CSV), "classes": CLASSES}, indent=2),
        encoding="utf-8",
    )
    print("JAFFE Experiment G evaluation complete. All checkpoint SHA-256 hashes verified unchanged.")


if __name__ == "__main__":
    main()
