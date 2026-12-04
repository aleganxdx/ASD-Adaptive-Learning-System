"""Offline audit of existing engagement_score() heuristic biases (Phase J6)
and temporal smoother engineering stability (Phase J12).
"""

import csv
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from multimodal import EngagementTemporalSmoother, engagement_score, estimate_engagement_canonical

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(PROJECT_ROOT, "model", "experiment_j")
CREMA_PREDS = os.path.join(PROJECT_ROOT, "model", "experiment_i", "development_eval_predictions.csv")


def audit_heuristic_bias():
    # 1. Controlled visual-only projection across emotions (fixed task_accuracy=80, interaction=100)
    emo_sweep = {}
    for emo in ("Happy", "Neutral", "Sad", "Angry"):
        h_score, h_feats = engagement_score(
            face_emotion=emo, face_confidence=0.90,
            voice_emotion=emo, voice_confidence=0.90,
            gaze_score=80, gaze_confidence=0.90,
            task_accuracy=80, interaction_score=100,
        )
        c_res = estimate_engagement_canonical(
            face_available=True, face_emotion=emo, face_confidence=0.90,
            voice_available=True, voice_emotion=emo, voice_confidence=0.90,
            gaze_score=80, gaze_confidence=0.90,
            task_accuracy=80, interaction_score=100,
        )
        emo_sweep[emo] = {
            "heuristic_score": h_score,
            "heuristic_label": "engaged" if (h_score or 0) >= 50 else "disengaged",
            "canonical_score": c_res["engagement_score"],
            "canonical_level": c_res["engagement_level"],
        }

    # 2. Gaze sweep (Happy face, 80% task_accuracy)
    gaze_sweep = {}
    for g in (100, 50, 0):
        h_score, _ = engagement_score(
            face_emotion="Neutral", face_confidence=0.90,
            gaze_score=g, gaze_confidence=0.90,
            task_accuracy=80, interaction_score=100,
        )
        c_res = estimate_engagement_canonical(
            face_available=True, face_emotion="Neutral", face_confidence=0.90,
            gaze_score=g, gaze_confidence=0.90,
            task_accuracy=80, interaction_score=100,
        )
        gaze_sweep[str(g)] = {
            "heuristic_score": h_score,
            "canonical_score": c_res["engagement_score"],
        }

    # 3. Visual-only projection on CREMA-D dev_eval F2+H3 predictions (no fabricated interaction)
    crema_proj = {}
    if os.path.exists(CREMA_PREDS):
        with open(CREMA_PREDS, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        by_gt = {}
        for r in rows:
            gt = r["ground_truth_emotion"]
            sc, _ = engagement_score(
                face_emotion=r["face_pred"], face_confidence=float(r["face_confidence"]),
                voice_emotion=r["voice_pred"], voice_confidence=float(r["voice_confidence"]),
            )
            by_gt.setdefault(gt, []).append(sc)
        crema_proj = {
            k: {
                "count": len(v),
                "mean_visual_heuristic_score": round(float(np.mean(v)), 2),
                "pct_labeled_disengaged_lt50": round(float(np.mean([x < 50 for x in v])) * 100.0, 2),
            }
            for k, v in sorted(by_gt.items())
        }

    return {"emotion_sweep": emo_sweep, "gaze_sweep": gaze_sweep, "crema_visual_projection": crema_proj}


def evaluate_temporal_stability():
    rng = np.random.default_rng(20261127)
    # Engineering sequence: stable 0.80 -> noisy 20 steps -> dropout (None x 5) -> step to 0.40
    base = [0.80] * 10 + list(np.clip(0.80 + rng.normal(0, 0.12, 20), 0.0, 1.0)) + [None] * 5 + [0.40] * 15
    configs = [
        ("raw_unsmoothed", None, 1.0, 1),
        ("ema_alpha_0.25", "ema", 0.25, 5),
        ("ema_alpha_0.35", "ema", 0.35, 5),
        ("ema_alpha_0.50", "ema", 0.50, 5),
        ("rolling_mean_5", "rolling_mean", 0.35, 5),
        ("rolling_median_5", "rolling_median", 0.35, 5),
    ]
    out = {}
    for name, method, alpha, win in configs:
        if method is None:
            seq = [x for x in base if x is not None]
        else:
            sm = EngagementTemporalSmoother(method=method, alpha=alpha, window_size=win)
            seq = [sm.update(x, "s1") for x in base]
            seq = [x for x in seq if x is not None]
        noisy_part = seq[10:30]
        diffs = np.abs(np.diff(noisy_part))
        out[name] = {
            "noisy_std": round(float(np.std(noisy_part)), 4),
            "noisy_mean_abs_step_delta": round(float(np.mean(diffs)), 4),
            "final_after_step_to_0.40": round(float(seq[-1]), 4),
        }
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    bias = audit_heuristic_bias()
    temp = evaluate_temporal_stability()
    with open(os.path.join(OUT_DIR, "missing_feature_results.json"), "w", encoding="utf-8") as f:
        json.dump(bias, f, indent=2)
    with open(os.path.join(OUT_DIR, "temporal_stability_results.json"), "w", encoding="utf-8") as f:
        json.dump(temp, f, indent=2)
    print("Heuristic bias audit:", json.dumps(bias, indent=2))
    print("Temporal stability:", json.dumps(temp, indent=2))


if __name__ == "__main__":
    main()
