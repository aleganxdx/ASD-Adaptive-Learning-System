# Experiment K: Adaptive Learning Evaluation, BKT and Thompson Sampling Report

## 1. Executive Summary
Experiment K audited and mathematically verified the adaptive learning engine (`backend/question_engine.py`, `backend/bandit_policies.py`), evaluated BKT on **282,969 real educational interactions** from **ASSISTments 2009–2010 Skill Builder (Corrected CSV)**, ran controlled stationary bandit and dynamic learner progression simulations, corrected the saturated reward function behind experimental flags, and verified **66/66 automated tests**.

**Key Outcomes**:
- **BKT Mathematical Verification**: `update_bkt()` matches exact standard BKT posterior and learning-transition equations (`test_experiment_k_bkt.py` passed, `0` invalid probabilities).
- **Knowledge Tracing on ASSISTments (`44,589` held-out test interactions, `604` unseen students)**:
  - **K-BKT5 (`skill_specific_bkt`)**: **71.57% accuracy**, **0.7192 AUROC** (`95%` student CI `[0.7044, 0.7363]`), **0.5636 Log Loss**, **0.1903 Brier**, **0.0093 ECE** — outperforming global rate (`0.5000` AUROC), skill rate (`0.6258`), student history (`0.6689`), uncalibrated production BKT (`0.6430`), fitted global BKT (`0.6839`), and PFA Logistic (`0.7073`).
- **Reward Saturation Defect Verified**: Legacy `calculate_reward()` sets `reward = 1.0` when `is_correct == True` and clips to `[0.0, 1.0]`, making its attention/emotion/speed bonuses mathematically redundant.
- **Experimental Mastery-Constrained Policy (`select_next_question_experimental` + `calculate_experimental_reward`)**: Eliminates emotion/gaze penalties (`Happy_to_Angry` and `High_gaze_to_low_gaze` counterfactuals produce `0` academic changes) and achieves `0.6871` final latent mastery (`100%` topic coverage) vs. `0.4873` (`63.33%` coverage) under legacy Angry bias in `logistic_irt` simulations.

---

## 2. Architecture Audit & Dataset Preparation (Phases K0–K3)
- Full architecture audit: [experiment_k_adaptive_learning_audit.md](file:///d:/projects/ASD-main/docs/experiment_k_adaptive_learning_audit.md).
- **ASSISTments 2009–2010 Skill Builder (Corrected CSV)** (`tools/prepare_knowledge_tracing_dataset.py`, `SEED = 20261127`):
  - `346,860` raw rows -> `282,969` retained rows across `4,027` students and `149` skills (`63,755` missing `skill_id` and `136` `<2`-interaction sequences excluded).
  - Student-independent split: `train` `195,303` (`2,819` students, `65.79%` correct), `validation` `43,077` (`604` students, `0` unseen skills), `test` `44,589` (`604` students, `0` unseen skills).
  - **Leakage Checks**: `0` student overlap, `0` `order_id` overlap.
  - **Offline Policy Evaluation Limitation (Phase K15)**: ASSISTments lacks logged action propensities and alternative-action counterfactuals; therefore, it is used strictly for chronological BKT prediction evaluation, while adaptive policies are compared in controlled synthetic environments.

---

## 3. BKT Fitting & Evaluation (Phases K4–K6)
- **Production BKT (`K-BKT3`)**: `L0=0.1, T=0.1, G=0.25, S=0.1` -> `61.37%` Acc, `0.6430` AUROC, `0.6489` Log Loss, `0.1335` ECE (under-predicts on ASSISTments due to `L0=0.1` vs. `0.658` base rate).
- **Fitted Global BKT (`K-BKT4`)**: `L0=0.74941, T=0.05067, G=0.27118, S=0.20704` (`G+S = 0.47822 < 1.0`) -> `70.71%` Acc, `0.6839` AUROC, `0.5838` Log Loss, `0.0268` ECE.
- **Skill-Specific BKT (`K-BKT5`, 108/149 skills with support >= 200)**: `71.57%` Acc, `0.7192` AUROC, `0.8199` AUPRC, `0.5636` Log Loss, `0.1903` Brier, `0.0093` ECE.
- *Note*: Public ASSISTments parameters are **not** automatically deployed to the application's 3-topic question bank (`ENABLE_EXPERIMENTAL_ADAPTATION = False`).

---

## 4. Bandit, Learner Progression & Counterfactuals (Phases K7–K14)
Full comparison tables are in [experiment_k_comparison.md](file:///d:/projects/ASD-main/model/experiment_k/experiment_k_comparison.md).
- **Stationary Bandit (`separated_4_arms`, 100 seeds × 500 decisions)**: Thompson Sampling achieved highest mean reward (`0.7767`), lowest pseudo-regret (`12.87`), and highest optimal-arm frequency (`89.13%`).
- **Dynamic Learner Progression (`logistic_irt`)**: `mastery_constrained_thompson` and `contextual_assistance` achieved `0.6871` final latent mastery (`+0.4937` gain, `100%` topic coverage, `0.0227` difficulty oscillation), whereas `existing_production` under Angry bias stalled at `0.4873` (`63.33%` coverage).
- **Counterfactual Invariance**: `Happy_to_Angry`, `High_gaze_to_low_gaze`, and `Visible_to_unavailable_face` altered `existing_production` decisions, while `performance_only` and `contextual_assistance` preserved `100%` academic invariance (`False` change).

---

## 5. Scalability, Integration & Study Readiness (Phases K16–K20)
- **Scalability (`benchmark_adaptive_learning.py`)**: `0.0133 ms`/decision at `3` topics / `90` questions; `0.3296 ms`/decision at `100` topics / `5,000` questions.
- **Automated Tests**: **`66 passed in 21.12s`** across all 12 test suites (`test_facial_emotion_model.py` through `test_experiment_k_integration.py`, `test_bandit_policies.py`, `test_question_repetition.py`).
- **Experimental Flags (`backend/config.py`)**: `ENABLE_EXPERIMENTAL_ADAPTATION = False`, `BKT_PARAMETER_MODE = "production"`, `BANDIT_REWARD_MODE = "legacy"`, `ADAPTIVE_POLICY_MODE = "production"`.
- **Study Protocol**: Updated draft in [adaptive_learning_study_protocol_draft.md](file:///d:/projects/ASD-main/docs/adaptive_learning_study_protocol_draft.md) (**NOT APPROVED / pending ethics review**).
- **System Readiness**: All algorithmic components (F2, H3, I4, canonical non-penalizing engagement, verified BKT, and mastery-constrained Thompson Sampling) are implemented behind non-production feature flags and verified for final deployment/system integration review.
