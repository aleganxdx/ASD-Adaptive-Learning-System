# Experiment F Report: Joint-Dataset Facial Emotion Recognition Training (FER2013 + KDEF)

**Date**: 2026-11-27  
**Project**: ASD Adaptive Learning System  
**Production Model**: `model/emotion_model.h5` (preserved, NOT replaced)

---

## 1. Motivation & Objective

Experiments D and E revealed a clear domain trade-off:
- **D2 (`residual_cnn_l2`, FER2013-only)**: `74.46%` on FER2013 (`0.7285` Macro-F1), `71.64%` zero-shot on KDEF (Neutral recall collapsed to `17.86%`).
- **E1 (`kdef_residual_cnn_ft`, KDEF-only fine-tune)**: `93.73%` on KDEF (`0.9369` Macro-F1), but FER2013 accuracy degraded to `61.55%` (catastrophic forgetting).

**Experiment F** tests whether **joint multi-dataset training (`FER2013 + KDEF`)** under three controlled sampling ratios (`F1: natural 93.4/6.6`, `F2: 75/25`, `F3: 50/50`) retains FER2013's in-the-wild robustness while achieving `90%+` accuracy on KDEF's controlled, subject-independent expressions.

---

## 2. Dataset Verification & Leakage Audit

Verified via SHA-256 hashing and subject-ID parsing prior to training:

| Dataset | Split | Images | Subjects | Overlap / Leakage |
|---|---|---:|---|---|
| **FER2013** (`dataset/train_clean/`) | Train (`SEED=20261125`) | 16,258 | N/A | 0 hash overlap with FER2013 test |
| **FER2013** (`dataset/train_clean/`) | Val (`SEED=20261125`) | 4,065 | N/A | 0 hash overlap with FER2013 test |
| **FER2013** (`dataset/test/`) | Dev Eval | 5,212 (5,179 unique hashes) | N/A | Previously used in dev iterations |
| **KDEF** (`dataset/kdef_clean/`) | Train (24F, 24M) | 1,151 | 48 | 0 subject/hash overlap with val/test |
| **KDEF** (`dataset/kdef_clean/`) | Val (4F, 4M) | 191 | 8 | 0 subject/hash overlap with train/test |
| **KDEF** (`dataset/kdef_clean/`) | Held-Out Dev Eval (7F, 7M) | 335 | 14 | 0 subject/hash overlap with train/val |
| **Cross-Dataset (FER vs KDEF)** | All | 27,212 total | — | **0** SHA-256 hash overlap |

---

## 3. Controlled Training & Sampling Configuration

All three experiments (`training/train_experiment_f.py`) were initialized **independently** from `model/experiment_residual_cnn_l2/residual_cnn_l2_best.h5` (`913,188` params, `13` L2-regularized layers at `1e-4` verified active), with a fresh `Adam(lr=5e-4)` optimizer:

- **Input**: `(48, 48, 1)` grayscale `float32` normalized to `[0, 1]` (matching `preprocess_face()` in `backend/emotion_engine.py`).
- **Class Mapping**: `Angry: 0, Happy: 1, Neutral: 2, Sad: 3`.
- **Class Weights**: `{0: 1.18, 1: 0.75, 2: 1.05, 3: 1.32}` (D2 Sad-boost weights).
- **Augmentation**: Expression-preserving (`rotation=10°, shift=0.06, zoom=0.06, horizontal_flip=True`; no brightness/shear).
- **Fixed Compute Budget**: `273` optimizer steps/epoch (`batch_size=64`), max `55` epochs, `ReduceLROnPlateau(factor=0.5, patience=4)`, `EarlyStopping(patience=10)` on:
  `joint_validation_score = 0.5 * fer_val_macro_f1 + 0.5 * kdef_val_macro_f1`.

### Actual Sampling Distributions

| Experiment | Target Ratio | Epochs Run (Best) | Updates | FER Exposures | KDEF Exposures | KDEF Exposures / Epoch | Effective Class Counts (A / H / N / S) |
|---|---|---:|---:|---:|---:|---:|---|
| **F1:** `joint_fer_kdef_natural` | 93.4% / 6.6% | 40 (30) | 10,920 | 650,380 (93.39%) | 46,044 (6.61%) | 1,151.1 (1.0×) | 132,574 / 236,541 / 165,938 / 161,371 |
| **F2:** `joint_fer_kdef_75_25` | 75% / 25% | 26 (16) | 7,098 | 340,752 (75.00%) | 113,584 (25.00%) | 4,368.6 (3.8×) | 91,778 / 146,117 / 109,301 / 107,140 |
| **F3:** `joint_fer_kdef_50_50` | 50% / 50% | 30 (20) | 8,190 | 262,112 (50.00%) | 262,112 (50.00%) | 8,737.1 (7.6×) | 114,456 / 156,230 / 127,552 / 125,986 |

---

## 4. Validation & Development Evaluation Results

### Multi-Dataset Validation at Best Epoch (Used for Model Selection)

| Experiment | Best Epoch | FER Val Acc | FER Val F1 | KDEF Val Acc | KDEF Val F1 | `joint_validation_score` | Harmonic Mean F1 | Worst-Domain F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **F1** (`natural`) | 30 | 73.28% | **0.7116** | 96.86% | 0.9685 | 0.8401 | **0.8204** | **0.7116** |
| **F2** (`75_25`) | 16 | 72.40% | 0.7029 | 98.43% | 0.9841 | 0.8435 | 0.8201 | 0.7029 |
| **F3** (`50_50`) | 20 | 72.20% | 0.6991 | **98.95%** | **0.9895** | **0.8443** | 0.8194 | 0.6991 |

### Complete 8-Model Comparison (Unified Hardware & Latency Benchmark)

*(All models benchmarked under identical conditions: 5 warm-up calls, 100 single-sample CPU calls; `preprocess_face()`-aligned BGR→Resize→Gray/RGB evaluation.)*

| Model | Params | Size (MB) | FER2013 Acc | FER2013 F1 | KDEF Acc | KDEF F1 | Domain-Bal Acc | Domain-Bal F1 | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Production CNN | 913,188 | 10.66 | 73.43% | 0.7170 | 74.33% | 0.7090 | 73.88% | 0.7130 | 18.53 | 18.04 | 22.85 |
| `residual_cnn_sad_boost` | 913,188 | 10.66 | 73.70% | 0.7201 | 68.66% | 0.6635 | 71.18% | 0.6918 | 24.80 | 21.50 | 44.56 |
| `residual_cnn_l2` (D2) | 913,188 | 10.66 | **74.46%** | **0.7285** | 71.64% | 0.6821 | 73.05% | 0.7053 | 18.55 | 18.31 | 21.48 |
| `kdef_residual_cnn_ft` (E1) | 913,188 | 10.66 | 62.66% | 0.6003 | 93.73% | 0.9368 | 78.20% | 0.7686 | 20.49 | 19.84 | 26.24 |
| `kdef_mobilenetv2` (E2) | 2,422,468 | 24.90 | 26.96% | 0.2468 | 90.15% | 0.9018 | 58.55% | 0.5743 | 69.74 | 61.97 | 111.47 |
| **F1:** `joint_fer_kdef_natural` | 913,188 | 10.66 | 73.83% | 0.7205 | 94.03% | 0.9398 | 83.93% | 0.8301 | 21.48 | 20.84 | 26.17 |
| **F2:** `joint_fer_kdef_75_25` | 913,188 | 10.66 | **74.31%** | **0.7254** | 93.73% | 0.9373 | 84.02% | **0.8313** | **20.42** | **20.01** | **24.73** |
| **F3:** `joint_fer_kdef_50_50` | 913,188 | 10.66 | 73.23% | 0.7135 | **94.93%** | **0.9491** | **84.08%** | **0.8313** | 24.05 | 20.84 | 33.65 |

### Per-Class Results — F2 (`joint_fer_kdef_75_25`, Best Balanced Trade-Off)

- **FER2013 Dev Eval (5,212: 3,873 correct / 1,339 incorrect)**:
  - Angry: P=`0.6606`, R=`0.7255`, F1=`0.6915` (`958`)
  - Happy: P=`0.9105`, R=`0.8715`, F1=`0.8906` (`1,774`)
  - Neutral: P=`0.6474`, R=`0.7088`, F1=`0.6767` (`1,233`)
  - Sad: P=`0.6817`, R=`0.6079`, F1=`0.6426` (`1,247`)
- **KDEF Held-Out Eval (335: 311 correct / 24 incorrect in native grayscale, 314/335 = 93.73% via BGR-resize)**:
  - Angry: P=`0.9070`, R=`0.9286`, F1=`0.9176` (`84`)
  - Happy: P=`0.9881`, R=`0.9881`, F1=`0.9881` (`84`)
  - Neutral: P=`0.9405`, R=`0.9405`, F1=`0.9405` (`84`)
  - Sad: P=`0.8765`, R=`0.8554`, F1=`0.8659` (`83`)

---

## 5. Error & Subgroup Analysis

1. **Catastrophic Forgetting Mitigated**: Joint training recovered FER2013 accuracy from E1's `61.55%–62.66%` back to `73.83%` (F1), `74.31%` (F2), and `73.23%` (F3).
2. **KDEF Neutral Recall Fixed**: KDEF Neutral recall jumped from D2's `17.86%` zero-shot to `97.62%` (F1), `94.05%` (F2), and `95.24%` (F3).
3. **Overfitting at 50/50**: F3 (`50/50`, `7.6×` KDEF repetition/epoch) reached `88.52%` train accuracy while FER2013 val accuracy dipped to `72.20%` (`73.23%` dev eval), showing mild overfitting to KDEF. F2 (`75/25`) avoided this trade-off (`74.31%` FER2013, `93.73%` KDEF).
4. **KDEF Subgroup Breakdown (n = 335, 14 subjects — interpret cautiously)**:
   - **Angle**: Frontal `S` (`n=112`): `97.32%` (F1), `95.54%` (F2), `96.43%` (F3); Non-frontal `HL/HR` (`n=223`): `92.38%` (F1), `91.48%` (F2), `94.17%` (F3).
   - **Gender**: Male (`n=168`): `95.24%` (F1), `94.64%` (F2), `97.02%` (F3); Female (`n=167`): `92.81%` (F1), `91.02%` (F2), `92.81%` (F3).

---

## 6. Stability, Integration Readiness & Limitations

- **Stability Verification**: Repeated multi-seed runs (2 additional seeds × ~45 min each on CPU) were **not** executed due to CPU-only compute constraints; documented as a remaining verification item.
- **Integration Tests (`tools/test_facial_emotion_model.py`)**: Fixed `test_backup_model_exists` to check the production `model/` directory rather than `os.path.dirname(MODEL_PATH)`. **24/24 tests passed** for:
  - Production `model/emotion_model.h5`
  - F3 (`joint_fer_kdef_50_50/best_model.h5`)
  - F2 (`joint_fer_kdef_75_25/best_model.h5`)
- **Live Webcam / Flask API**: Physical webcam streaming was not tested in this headless run (marked as pending manual verification).
- **85% Target**: Achieved on **KDEF** (`93.73%–94.93%`), **not** achieved on **FER2013** (`73.23%–74.31%`) or **domain-balanced accuracy** (`83.93%–84.08%`).
- **Recommendation for Experiment G**: Evaluate the leading candidates (**F2 `joint_fer_kdef_75_25`** and **F3 `joint_fer_kdef_50_50`**) on a genuinely untouched external dataset (e.g., **RAF-DB** or **AffectNet**) before any production replacement.
