# Experiment H: Voice Emotion Recognition Improvement Report

## 1. Executive Summary
Experiment H investigated speaker-independent transfer learning on `superb/wav2vec2-base-superb-er` to resolve severe class imbalance (Angry over-prediction, Happy/Neutral collapse) in the voice emotion recognition module without modifying the production pipeline (`backend/voice_engine.py`) or facial models (`model/emotion_model.h5`).

**Key Outcomes**:
- **H3 (`h3_wav2vec2_joint_crema_ravdess`)** is the **recommended candidate** for future deployment:
  - **CREMA-D (`development_eval`, 970 clips, 18 held-out speakers)**: **79.59% accuracy**, **0.7923 Macro-F1** (up from **43.61%** / **0.3821** baseline; McNemar `p = 1.12e-66`), ECE reduced from **0.3941** to **0.0977**, 0 errors, 0 fallbacks.
  - **RAVDESS (`external_eval`, 168 clips, 6 held-out speakers)**: **79.76% accuracy**, **0.7831 Macro-F1** (up from **40.48%** / **0.3269** baseline; McNemar `p = 1.84e-13`), ECE reduced from **0.3725** to **0.1154**.
  - **Domain-Balanced Average**: **79.68% accuracy**, **0.7877 Macro-F1**.
- **H2 (`h2_wav2vec2_crema_partial_ft`)** achieved the highest single-corpus CREMA-D score (**81.55% accuracy**, **0.8133 Macro-F1**, McNemar `p = 2.03e-73`), but failed to generalize to RAVDESS (**42.26% accuracy**, **0.3617 Macro-F1**), demonstrating single-corpus domain overfitting.

---

## 2. Dataset Preparation & Leakage Verification
Manifests were generated deterministically (`SEED = 20261127`) by `tools/prepare_voice_datasets.py` under `dataset/voice/manifests/` using canonical labels `EMOTION_TO_ID = {"angry": 0, "happy": 1, "neutral": 2, "sad": 3}`:

| Split | Samples | Speakers | Datasets | Notes |
|---|---:|---:|---|---|
| `train` | 3,727 | 76 | CREMA-D (3,335) + RAVDESS (392) | 4-class speech only |
| `validation` | 706 | 15 | CREMA-D (594) + RAVDESS (112) | Speaker-independent |
| `development_eval` | 970 | 18 | CREMA-D (970) | Held-out speakers `1074`–`1091` (1 silent/unreadable clip excluded) |
| `external_eval` | 168 | 6 | RAVDESS (168) | Held-out 3M + 3F speakers; never used in training/val |

**Leakage Audit**: `0` speaker overlaps, `0` raw file SHA-256 overlaps, and `0` 16 kHz PCM SHA-256 overlaps across all split pairs.

---

## 3. Training Configurations (`training/train_experiment_h_voice.py`)
All runs were executed on **NVIDIA GeForce RTX 3050 Laptop GPU** (`torch==2.2.2+cu121`, AMP `fp16`, `max_duration=4.0s`, class-weighted CrossEntropyLoss):

| Run | Mode | Trainable Params | Best Epoch | Val Macro-F1 | Train Time |
|---|---|---:|---:|---:|---:|
| **H1** `h1_wav2vec2_crema_frozen` | Frozen encoder, head-only | 197,892 (0.21%) | 5 / 12 | 0.8001 | 1301.2 s |
| **H2** `h2_wav2vec2_crema_partial_ft` | Top-4 transformer layers + head + aug | 28,550,916 (30.19%) | 8 / 8 | 0.7798 | 975.8 s |
| **H3** `h3_wav2vec2_joint_crema_ravdess` | Top-4 transformer layers + head + aug (Joint) | 28,550,916 (30.19%) | 7 / 8 | 0.7781 | 1195.0 s |

---

## 4. Evaluation Results

### 4.1 CREMA-D (`development_eval`: 970 clips, 18 speakers)
| Model | Acc | Macro-F1 | ECE | Brier | Angry R | Happy R | Neutral R | Sad R | 95% Boot CI (Acc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`superb/wav2vec2-base-superb-er`) | 43.61% | 0.3821 | 0.3941 | 0.9152 | 0.9405 | 0.1032 | 0.1535 | 0.5060 | [0.3969, 0.4752] |
| **H1** `wav2vec2_crema_frozen` | 71.75% | 0.7077 | 0.1359 | 0.3996 | 0.9365 | 0.4563 | 0.9302 | 0.5777 | [0.6639, 0.7722] |
| **H2** `wav2vec2_crema_partial_ft` | **81.55%** | **0.8133** | **0.0821** | **0.2945** | 0.9683 | **0.6825** | 0.8465 | **0.7689** | [0.7660, 0.8588] |
| **H3** `wav2vec2_joint_crema_ravdess` | 79.59% | 0.7923 | 0.0977 | 0.3177 | 0.9643 | 0.6071 | **0.8791** | 0.7450 | [0.7412, 0.8426] |

### 4.2 RAVDESS (`external_eval`: 168 clips, 6 speakers)
| Model | Acc | Macro-F1 | ECE | Brier | Angry R | Happy R | Neutral R | Sad R | 95% Boot CI (Acc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`superb/wav2vec2-base-superb-er`) | 40.48% | 0.3269 | 0.3725 | 0.8869 | 0.9375 | 0.1458 | 0.6250 | 0.0208 | [0.3690, 0.4405] |
| **H1** `wav2vec2_crema_frozen` | 42.26% | 0.2956 | 0.3990 | 0.8303 | 0.9792 | 0.3750 | 0.0000 | 0.1250 | [0.3690, 0.4762] |
| **H2** `wav2vec2_crema_partial_ft` | 42.26% | 0.3617 | 0.4463 | 0.9454 | 1.0000 | 0.2500 | 0.3333 | 0.0625 | [0.3810, 0.4881] |
| **H3** `wav2vec2_joint_crema_ravdess` | **79.76%** | **0.7831** | **0.1154** | **0.3438** | 0.9375 | **0.8958** | **0.7917** | **0.5625** | [0.7024, 0.8750] |

---

## 5. Error Analysis & Latency Benchmark

### 5.1 CREMA-D Accuracy by Vocal Intensity (`error_analysis_intensity.json`)
- **Baseline**: `HI` 46.30%, `LO` 42.59%, `MD` 53.70%, `XX` 42.82%
- **H2**: `HI` 68.52%, `LO` 85.19%, `MD` 85.19%, `XX` 81.93%
- **H3**: `HI` 68.52%, `LO` 81.48%, `MD` 83.33%, `XX` 79.95%
- Remaining errors on CREMA-D are primarily `Happy -> Angry` (65/252 in H3, 57/252 in H2) and `Sad -> Neutral` (49/251 in H3, 43/251 in H2).

### 5.2 Latency & Footprint (`tools/benchmark_voice_models.py`, 30 clips)
| Model | Params | Disk (MB) | CPU E2E Mean (p95) | CUDA E2E Mean (p95) |
|---|---:|---:|---:|---:|
| Baseline (`superb`) | 94,569,617 | — | 189.17 ms (222.92 ms) | 28.20 ms (32.59 ms) |
| **H1** | 94,569,617 | 361.05 | 181.44 ms (201.73 ms) | 26.11 ms (30.10 ms) |
| **H2** | 94,569,617 | 361.04 | 181.46 ms (202.43 ms) | 26.25 ms (30.69 ms) |
| **H3** | 94,569,617 | 361.05 | **179.06 ms (200.72 ms)** | **26.06 ms (30.43 ms)** |

---

## 6. Integration & Compatibility Verification
- `pytest tools/test_voice_emotion.py tools/test_multimodal.py tools/test_end_to_end_pipeline.py -v`: **11 passed in 119.56s**.
- Production `backend/voice_engine.py` and `model/emotion_model.h5` remain completely unmodified.
- Interactive manual test script added at `tools/test_microphone_emotion_manual.py`.
