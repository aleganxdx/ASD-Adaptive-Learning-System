import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from transformers import AutoConfig, Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EMOTIONS = ["angry", "happy", "neutral", "sad"]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}

BASELINE_LABEL_MAP = {
    "neu": "neutral",
    "neutral": "neutral",
    "ang": "angry",
    "angry": "angry",
    "anger": "angry",
    "hap": "happy",
    "happy": "happy",
    "happiness": "happy",
    "sad": "sad",
    "sadness": "sad",
}


def load_audio_16k_mono(audio_path: str, max_duration_sec: float | None = None) -> np.ndarray:
    data, sr = sf.read(audio_path, dtype="float32")
    if len(data) == 0:
        raise ValueError("Empty audio")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != 16000:
        g = math.gcd(16000, int(sr))
        data = resample_poly(data.astype(np.float32), 16000 // g, int(sr) // g).astype(np.float32)
    else:
        data = data.astype(np.float32)
    if max_duration_sec is not None:
        max_len = int(max_duration_sec * 16000)
        if len(data) > max_len:
            data = data[:max_len]
    return data


def compute_ece_and_brier(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / len(y_true)) * abs(bin_acc - bin_conf)

    one_hot = np.eye(probs.shape[1])[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return float(ece), brier


def speaker_bootstrap_ci(rows: list[dict], n_boot: int = 1000, seed: int = 20261127):
    rng = np.random.default_rng(seed)
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker_id"]].append(r)
    speakers = sorted(by_spk.keys())
    if len(speakers) < 2:
        return {}

    accs, mf1s = [], []
    for _ in range(n_boot):
        sampled = rng.choice(speakers, size=len(speakers), replace=True)
        yt, yp = [], []
        for s in sampled:
            for r in by_spk[s]:
                yt.append(EMOTION_TO_ID[r["true_label"]])
                yp.append(EMOTION_TO_ID[r["pred_label"]])
        accs.append(accuracy_score(yt, yp))
        mf1s.append(f1_score(yt, yp, average="macro", zero_division=0))

    return {
        "accuracy_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "macro_f1_ci95": [round(float(np.percentile(mf1s, 2.5)), 4), round(float(np.percentile(mf1s, 97.5)), 4)],
        "n_speakers": len(speakers),
        "n_boot": n_boot,
    }


def mcnemar_test(y_true, pred_a, pred_b):
    a_ok = np.array(pred_a) == np.array(y_true)
    b_ok = np.array(pred_b) == np.array(y_true)
    n01 = int(np.sum((~a_ok) & b_ok))
    n10 = int(np.sum(a_ok & (~b_ok)))
    denom = n01 + n10
    if denom == 0:
        return {"n01_b_better": n01, "n10_a_better": n10, "chi2_cc": 0.0, "p_value": 1.0}
    chi2_cc = ((abs(n01 - n10) - 1.0) ** 2) / denom if abs(n01 - n10) >= 1 else 0.0
    from scipy.stats import chi2
    p_val = float(chi2.sf(chi2_cc, df=1))
    return {"n01_b_better": n01, "n10_a_better": n10, "chi2_cc": round(float(chi2_cc), 4), "p_value": p_val}


def plot_confusion(cm: np.ndarray, title: str, out_path: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(EMOTIONS)),
        yticks=np.arange(len(EMOTIONS)),
        xticklabels=EMOTIONS,
        yticklabels=EMOTIONS,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    model_path: str,
    manifest_csv: str,
    output_dir: str,
    split_name: str,
    is_baseline_superb: bool = False,
    baseline_preds_csv: str | None = None,
    device_str: str = "auto",
    max_duration_sec: float | None = None,
):
    os.makedirs(output_dir, exist_ok=True)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    from huggingface_hub import snapshot_download
    resolved_path = model_path if os.path.isdir(model_path) else snapshot_download(model_path, local_files_only=True)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(resolved_path, local_files_only=True)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(resolved_path, local_files_only=True).to(device)
    model.eval()
    id2label = model.config.id2label

    with open(manifest_csv, "r", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    pred_rows = []
    probs_list = []
    y_true = []
    y_pred = []
    errors = 0
    fallbacks = 0
    latencies_ms = []

    for row in manifest_rows:
        abs_audio = os.path.join(PROJECT_ROOT, row["audio_path"])
        true_label = row["emotion"]
        t0 = time.perf_counter()
        try:
            speech = load_audio_16k_mono(abs_audio, max_duration_sec=max_duration_sec)
            inputs = feature_extractor(speech, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = model(**inputs).logits[0].detach().cpu()
            raw_probs = torch.softmax(logits, dim=-1).numpy()

            # Reorder probabilities to canonical EMOTIONS = [angry, happy, neutral, sad]
            canonical_probs = np.zeros(len(EMOTIONS), dtype=np.float64)
            for idx, prob_val in enumerate(raw_probs):
                raw_lbl = str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
                mapped = BASELINE_LABEL_MAP.get(raw_lbl, raw_lbl) if is_baseline_superb else raw_lbl
                if mapped in EMOTION_TO_ID:
                    canonical_probs[EMOTION_TO_ID[mapped]] += float(prob_val)
            pred_idx = int(np.argmax(canonical_probs))
            pred_label = EMOTIONS[pred_idx]
            conf = float(canonical_probs[pred_idx])
            is_fb = False
        except Exception as e:
            errors += 1
            fallbacks += 1
            canonical_probs = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
            pred_idx = EMOTION_TO_ID["neutral"]
            pred_label = "neutral"
            conf = 0.0
            is_fb = True
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        probs_list.append(canonical_probs)
        y_true.append(EMOTION_TO_ID[true_label])
        y_pred.append(pred_idx)
        pred_rows.append({
            "utterance_id": row["utterance_id"],
            "dataset": row["dataset"],
            "speaker_id": row["speaker_id"],
            "audio_path": row["audio_path"],
            "true_label": true_label,
            "pred_label": pred_label,
            "confidence": round(conf, 6),
            "prob_angry": round(float(canonical_probs[0]), 6),
            "prob_happy": round(float(canonical_probs[1]), 6),
            "prob_neutral": round(float(canonical_probs[2]), 6),
            "prob_sad": round(float(canonical_probs[3]), 6),
            "is_fallback": is_fb,
            "latency_ms": round(lat_ms, 3),
        })

    probs_arr = np.vstack(probs_list)
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bacc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=list(range(len(EMOTIONS))), zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(len(EMOTIONS))))
    ece, brier = compute_ece_and_brier(probs_arr, y_true_arr)
    boot = speaker_bootstrap_ci(pred_rows)

    per_class = {}
    for i, emo in enumerate(EMOTIONS):
        per_class[emo] = {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }

    paired_vs_baseline = None
    if baseline_preds_csv and os.path.exists(baseline_preds_csv):
        with open(baseline_preds_csv, "r", encoding="utf-8") as bf:
            b_map = {r["utterance_id"]: r["pred_label"] for r in csv.DictReader(bf)}
        base_pred = [EMOTION_TO_ID[b_map[r["utterance_id"]]] for r in pred_rows if r["utterance_id"] in b_map]
        if len(base_pred) == len(y_true_arr):
            paired_vs_baseline = mcnemar_test(y_true_arr, base_pred, y_pred_arr)

    metrics = {
        "model_path": model_path,
        "split": split_name,
        "device": str(device),
        "samples": len(pred_rows),
        "speakers": len({r["speaker_id"] for r in pred_rows}),
        "inference_errors": errors,
        "fallbacks": fallbacks,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bacc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "mean_confidence": round(float(np.mean(np.max(probs_arr, axis=1))), 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "speaker_bootstrap": boot,
        "paired_vs_baseline": paired_vs_baseline,
    }

    pred_csv = os.path.join(output_dir, f"predictions_{split_name}.csv")
    with open(pred_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pred_rows)

    metrics_json = os.path.join(output_dir, f"metrics_{split_name}.json")
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report_txt = classification_report(y_true_arr, y_pred_arr, target_names=EMOTIONS, digits=4, zero_division=0)
    with open(os.path.join(output_dir, f"classification_report_{split_name}.txt"), "w", encoding="utf-8") as f:
        f.write(f"Model: {model_path}\nSplit: {split_name}\nAccuracy: {acc:.4f}\nMacro-F1: {macro_f1:.4f}\n\n")
        f.write(report_txt + "\nConfusion Matrix:\n" + str(cm) + "\n")

    plot_confusion(cm, f"{os.path.basename(model_path)} ({split_name})", os.path.join(output_dir, f"confusion_matrix_{split_name}.png"))
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--baseline-superb", action="store_true")
    parser.add_argument("--baseline-preds", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-duration", type=float, default=None)
    args = parser.parse_args()
    evaluate_model(
        model_path=args.model_path,
        manifest_csv=args.manifest,
        output_dir=args.output_dir,
        split_name=args.split_name,
        is_baseline_superb=args.baseline_superb,
        baseline_preds_csv=args.baseline_preds,
        device_str=args.device,
        max_duration_sec=args.max_duration,
    )


if __name__ == "__main__":
    main()
