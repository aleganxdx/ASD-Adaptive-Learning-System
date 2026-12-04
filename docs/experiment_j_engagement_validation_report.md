# Experiment J: Engagement Estimation, Behavioural Signal Analysis and Validation Report

## 1. Executive Summary
Experiment J audited the existing engagement estimator, investigated public engagement datasets, quantified behavioural biases in the current heuristic, and implemented an uncertainty-aware, non-penalizing canonical engagement estimator (`estimate_engagement_canonical` + `EngagementTemporalSmoother`) behind disabled-by-default flags (`ENABLE_EXPERIMENTAL_ENGAGEMENT = False`, `ENGAGEMENT_MODEL_PATH = None`, `ENGAGEMENT_MODE = "heuristic"`).

**Critical Findings**:
1. **Supervised Engagement Dataset Acquisition Blocked**: Both **DAiSEE** (`9,068` clips, `112` participants, ~15 GB, requires Google Form terms agreement) and **EngageNet** (`127` subjects, ~31 hrs, requires direct email/license request to IIT Ropar maintainers) are access-gated. Per project safety rules, **no synthetic or heuristic-generated engagement labels were manufactured**, and supervised training/validation (Phases J3–J5, J7–J9) is marked **blocked**.
2. **Systematic Bias in Existing Heuristic (`backend/multimodal.py`)**: Under identical `80%` task accuracy and `100` interaction score, the legacy heuristic drops from `86` (`Happy`) to `73` (`Neutral`), `58` (`Sad`), and `45` (`Angry`, labeled `"disengaged"`), and drops `32` points (`82 -> 50`) when gaze shifts from `100` to `0`. On CREMA-D F2+H3 visual-only predictions, it labels **97.22%** of `Angry` clips and **40.24%** of `Sad` clips as `"disengaged"`.
3. **Saturated Bandit Reward (`backend/question_engine.py:191-216`)**: `calculate_reward()` initializes `reward = 1.0` when `is_correct == True` and clamps to `[0.0, 1.0]`, making its attention/emotion/speed bonuses mathematically a no-op; however, `select_next_question()` still weights topic/difficulty selection by `attention` and `emotion`, creating a circular dependency with `task_accuracy -> engagement_score() -> attention`.
4. **Canonical Non-Penalizing Estimator**: `estimate_engagement_canonical()` preserves `0.8482` (`Very High`) uniformly across `Happy/Neutral/Sad/Angry`, never penalizes silence or slow responses, returns explicit `available=False` / `engagement_level="Unknown"` / `engagement_score=None` when evidence is insufficient, and passed `13/13` behavioural scenarios and `49/49` automated pytest checks.

---

## 2. Existing System Audit & Data Flow (Phase J0)
Full details are in [experiment_j_engagement_audit.md](file:///d:/projects/ASD-main/docs/experiment_j_engagement_audit.md).
- **Independent Training Status**: `model/engagement_model.joblib` does not exist; runtime always uses the heuristic.
- **BKT Isolation**: `update_bkt()` depends solely on `(child_id, topic, is_correct)` and is unaffected by emotion/gaze/engagement.
- **Session Isolation**: Legacy `camera.py` uses a single global `state` dict; `EngagementTemporalSmoother` isolates temporal state per `session_id`.

---

## 3. Dataset Acquisition Status (Phase J2)
| Dataset | Size / Participants | Official Access Gate | Status |
|---|---|---|---|
| **DAiSEE** (IIT Hyderabad) | 9,068 clips / 112 subjects (~15 GB) | Google Form registration + terms agreement required | **Blocked (access-gated)** |
| **EngageNet** (IIT Ropar) | ~31 hrs / 127 subjects | Direct email/license request to maintainers required | **Blocked (access-gated)** |

*Supervised 4-class/binary metrics, feature ablations, and participant-level bootstrap CIs remain pending legitimate dataset acquisition or approved learner study data.*

---

## 4. Heuristic Bias Audit, Counterfactuals & Temporal Stability (Phases J6, J10–J12)

### 4.1 Counterfactual Emotion & Gaze Sensitivity (`missing_feature_results.json`)
- **Emotion Sweep (`task_accuracy=80`, `interaction=100`, `gaze=80`)**:
  - Legacy Heuristic: `Happy=86`, `Neutral=73`, `Sad=58`, `Angry=45` (`disengaged`)
  - Canonical Estimator: `Happy=0.8482`, `Neutral=0.8482`, `Sad=0.8482`, `Angry=0.8482` (`Very High`)
- **Gaze Sweep (`Neutral`, `task_accuracy=80`, `interaction=100`)**:
  - Legacy Heuristic: `100 -> 82`, `50 -> 66`, `0 -> 50`
  - Canonical Estimator: `100 -> 0.8737`, `50 -> 0.8480`, `0 -> 0.8223`
- **CREMA-D Visual-Only Projection**: `Angry` mean `31.38` (`97.22% < 50`), `Sad` mean `48.51` (`40.24% < 50`), `Neutral` `61.95` (`8.37% < 50`), `Happy` `75.48` (`7.14% < 50`).

### 4.2 Behavioural Scenarios (`behavioural_scenario_results.json`)
- **13 / 13** engineering invariants passed across Neutral/Sad/Angry with correct answers, averted gaze, slow-but-correct, fast-incorrect, no-face with interaction, silent participation, all-unavailable (`Unknown`/`None`), stale emotion exclusion, conflicting emotions, and NaN/missing response timing.

### 4.3 Temporal Stability (`temporal_stability_results.json`, synthetic engineering sequence)
- `raw_unsmoothed`: noisy std `0.0980`, mean step delta `0.1366`
- `ema_alpha_0.35`: noisy std `0.0351`, mean step delta `0.0307`, post-step `0.4007`
- `rolling_median_5`: noisy std `0.0228`, mean step delta `0.0197`, post-step `0.4000`

---

## 5. Runtime Benchmark & Automated Tests (Phases J15–J17)
- **Concurrent Runtime (`tools/benchmark_engagement_runtime.py`, F2 CPU + H3 CUDA, 20 samples)**:
  - `heuristic`: Face `64.33 ms` (`15.54 FPS`), Voice `113.05 ms`, Engagement `0.6370 ms`, peak VRAM `419.5 MB`
  - `canonical_non_penalizing`: Face `26.07 ms` (`38.36 FPS`), Voice `52.21 ms`, Engagement + EMA `0.0435 ms`, RSS `419.2 -> 438.4 MB`, peak VRAM `419.5 MB`
  - `disabled`: Face `28.60 ms` (`34.97 FPS`), Voice `57.77 ms`, Engagement `0.0039 ms`, peak VRAM `419.5 MB`
- **Automated Tests**: `49 passed in 17.33s` across all 6 pytest suites.
- **Adult Live Verification**: Pending manual execution via [test_engagement_live_manual.py](file:///d:/projects/ASD-main/tools/test_engagement_live_manual.py).
- **Study Protocol**: Drafted in [engagement_learner_study_protocol_draft.md](file:///d:/projects/ASD-main/docs/engagement_learner_study_protocol_draft.md) (**NOT APPROVED / pending ethics review**).

---

## 6. Recommendation for Experiment K
1. Retain `ENABLE_EXPERIMENTAL_ENGAGEMENT = False` in production until institutional approval and independently coded learner data are obtained.
2. In Experiment K, decouple `select_next_question()` / `camera.py` difficulty from `ATTENTION_MAP` expression penalties (`Sad`/`Angry` -> Easy) and migrate `camera.py` to per-session state isolation.
