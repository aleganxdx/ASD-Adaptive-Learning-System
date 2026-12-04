# Consolidated Experimental Results (Experiments A–K)

> [!NOTE]
> Results below are strictly separated by dataset, split, and evaluation protocol. Heterogeneous metrics are never combined into a single system accuracy figure.

## 1. Facial Emotion Recognition (Experiments A–G)
- **Original Baseline CNN (`model/emotion_model.h5`)**: FER2013 `73.43%`, JAFFE Haar-crop `65.57%`.
- **D2 (`residual_cnn_l2`, 913,188 params)**: FER2013 dev test `74.46%` (Macro-F1 `0.7285`), KDEF zero-shot `71.64%`.
- **E1 (`kdef_residual_cnn_ft`)**: KDEF `93.73%`, FER2013 `61.55%` (forgetting).
- **F2 (`joint_fer_kdef_75_25`, Promoted Default)**: FER2013 dev test **`74.31%`**, KDEF dev benchmark **`93.73%`**, JAFFE external DNN-crop **`60.66%`** (production Haar `59.84%`), CPU model-only latency `15.25 ms`, E2E `30.66 ms`.
- **F3 (`joint_fer_kdef_50_50`)**: FER2013 `73.23%`, KDEF `94.93%`. *(Note: FER2013/KDEF repeated dev benchmarks are not untouched final test estimates.)*

## 2. Voice Emotion Recognition (Experiment H)
- **Baseline (`superb/wav2vec2-base-superb-er`)**: CREMA-D (`970` clips, `18` held-out speakers) `43.61%` (Macro-F1 `0.3821`); RAVDESS (`168` clips, `6` held-out speakers) `40.48%` (Macro-F1 `0.3269`).
- **H1 (`wav2vec2_crema_frozen`)**: CREMA-D `71.75%`, RAVDESS `42.26%`.
- **H2 (`wav2vec2_crema_partial_ft`)**: CREMA-D `81.55%`, RAVDESS `42.26%`.
- **H3 (`h3_wav2vec2_joint_crema_ravdess`, Promoted Default, 94.57M params, 361.05 MB)**: CREMA-D **`79.59%`** (Macro-F1 **`0.7923`**), RAVDESS held-out speakers **`79.76%`** (Macro-F1 **`0.7831`**), domain-balanced **`79.68%`**; CPU E2E `179.06 ms`, RTX 3050 CUDA E2E `26.06 ms`.

## 3. Multimodal Emotion Fusion (Experiment I — Paired CREMA-D, 970 clips, 18 speakers)
- **I1 Facial-only (F2)**: `51.75%` Acc, `0.5010` Macro-F1.
- **I2 Vocal-only (H3)**: `79.59%` Acc, `0.7923` Macro-F1.
- **I3 Equal-weight / I6 Val-optimised (`w_f=0.5`)**: `82.16%` Acc, `0.8194` Macro-F1.
- **I4 Confidence-weighted (Promoted Default)**: **`82.27%` Acc**, **`0.8206` Macro-F1** (`+2.68 pp` over H3, 95% speaker-cluster bootstrap CI `[+0.10 pp, +5.26 pp]`), `0` invalid outputs across 16 robustness scenarios.
- **I5 Quality-aware**: `80.82%` Acc, `0.8053` Macro-F1, `0.1031` ECE, `0.2905` Brier.

## 4. Engagement Estimation (Experiment J)
- **Dataset Acquisition**: DAiSEE & EngageNet access-gated (**blocked**); supervised engagement accuracy is **not** claimed.
- **Legacy Heuristic Bias**: Penalized `Angry` (`45` vs `Happy 86`) and averted gaze (`50` vs `100 -> 82`).
- **Canonical Non-Penalizing Estimator + EMA (`alpha=0.35`, Promoted Default)**: `13/13` behavioural scenarios passed, invariant across expressions (`0.8482`), explicit `Unknown`/`None` when unavailable, `0.0435 ms` latency.

## 5. Adaptive Learning (Experiment K)
- **ASSISTments 2009–2010 (`44,589` held-out test interactions, `604` unseen students)**:
  - **K-BKT5 (`skill_specific_bkt`)**: `71.57%` Acc, `0.7192` AUROC (`[0.7044, 0.7363]`), `0.5636` Log Loss, `0.0093` ECE (vs. global `0.5000`, PFA `0.7073`). *Deployed app retains production BKT parameters (`L0=0.1, T=0.1, G=0.25, S=0.1`).*
- **Bandit & Learner Simulations (Synthetic)**:
  - Stationary 4-arm Bernoulli (`100` seeds × `500` steps): Thompson Sampling `0.7767` mean reward, `12.87` regret, `89.13%` optimal arm.
  - Logistic IRT learner simulation (`40` learners × `45` steps): Mastery-Constrained Thompson Sampling `0.6871` final latent mastery (`100%` coverage) vs. `0.4873` (`63.33%` coverage) under legacy Angry bias.
