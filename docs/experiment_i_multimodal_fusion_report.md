# Experiment I: Multimodal Emotion Fusion and Candidate Integration Report

## 1. Executive Summary
Experiment I integrated provisional candidates **F2 (`joint_fer_kdef_75_25`)** and **H3 (`h3_wav2vec2_joint_crema_ravdess`)** behind non-production configuration overrides (`EMOTION_MODEL_PATH`, `VOICE_MODEL_PATH`, `VOICE_DEVICE`, `ENABLE_EXPERIMENTAL_FUSION = False`) and evaluated six fusion strategies on **1,564 paired CREMA-D audiovisual recordings** (`594` validation clips across `11` speakers; `970` held-out development evaluation clips across `18` speakers).

**Key Findings**:
- **Multimodal fusion outperformed the strongest unimodal model (H3)**:
  - **I4 (`fusion_confidence_weighted`)** achieved **82.27% accuracy**, **0.8206 Macro-F1**, and **82.75% balanced accuracy**, improving over **H3 voice-only (79.59% / 0.7923)** by **+2.68 pp accuracy** (`95%` speaker-cluster bootstrap CI: `[+0.10 pp, +5.26 pp]`) and **+0.0283 Macro-F1**, and over **F2 facial-only (51.75% / 0.5010)** by **+30.52 pp**.
  - **I3 (`fusion_equal_weight`)** and **I6 (`fusion_validation_optimised`, `face_weight = 0.5` frozen on validation)** both achieved **82.16% accuracy** and **0.8194 Macro-F1** (`+2.57 pp` over H3).
  - **I5 (`fusion_quality_reliability`)** achieved **80.82% accuracy**, **0.8053 Macro-F1**, and the lowest fusion Brier score (**0.2905**) and fusion ECE (**0.1031**).
- **85% Objective**: The 85% aspirational accuracy target was **not reached** (best achieved: **82.27%**), though **Macro-F1 ≥ 0.80** was achieved (`0.8206`).

---

## 2. Repository Audit & Experiment H Verification (Phase I0)
Full details are documented in [experiment_i_initial_audit.md](file:///d:/projects/ASD-main/docs/experiment_i_initial_audit.md). Key findings:
- Existing `predict_emotion()` and `predict_voice_emotion()` did not expose full 4-class probability vectors, and `fuse_emotion()` operated on categorical labels while silently defaulting to `"Neutral"` when both modalities were absent.
- Existing `camera.py` uses a single global `state` dict shared across requests.
- Historical CREMA-D had `971` clips (`252` Sad); Experiment H excluded `1` silent/unreadable Sad clip, leaving `970` valid clips (`251` Sad).
- Existing `tools/test_voice_emotion.py` exercised mock/empty WAV fallback only and did not load H3.

---

## 3. Checkpoints, Acquisition & Pairing Audit (Phases I1–I4)
- **F2 Facial**: `model/experiment_f/joint_fer_kdef_75_25/best_model.h5` (SHA-256: `5f332d5a9233af6b926a71a8a1e68d72acd218519ba63746f990d3cca183a782`)
- **H3 Vocal**: `model/experiment_h/h3_wav2vec2_joint_crema_ravdess/model.safetensors` (SHA-256: `15aaf9c0c9de63c9726e9baa6274d6b817bf1d4cb0ebfc1c6f3c56adae0bc896`)
- **CREMA-D VideoFlash Acquisition**: Selectively downloaded `1,564` `.flv` clips (`501.39 MB`, `0` failures) from the official CREMA-D repository (`ODbL 1.0` / `DbCL 1.0`) matching Experiment H validation and development_eval manifests.
- **Pairing Audit (`tools/prepare_multimodal_dataset.py`)**:
  - `validation_pairs.csv`: `594` pairs, `11` speakers (`154` Angry, `154` Happy, `132` Neutral, `154` Sad), `0` missing, `0` corrupted.
  - `development_eval_pairs.csv`: `970` pairs, `18` speakers (`252` Angry, `252` Happy, `215` Neutral, `251` Sad), `0` missing, `0` corrupted.
  - **Leakage**: `0` speaker overlap, `0` audio SHA-256 overlap, `0` video SHA-256 overlap.

---

## 4. Fusion, Complementarity, Calibration & Statistics (Phases I6–I7, I10–I11)

### 4.1 Strategy Comparison (`development_eval`, Complete Pairs = 970 = End-to-End 970)
| Strategy | Accuracy | Macro-F1 | Balanced Acc | ECE | Brier | 95% Boot CI (Acc) |
|---|---:|---:|---:|---:|---:|---|
| I1: Facial only (`f2`) | 51.75% | 0.5010 | 0.5306 | 0.1280 | 0.6470 | [0.4578, 0.5753] |
| I2: Vocal only (`h3`) | 79.59% | 0.7923 | 0.7989 | 0.0977 | 0.3177 | [0.7412, 0.8423] |
| I3: Equal-weight fusion | 82.16% | 0.8194 | 0.8265 | 0.1773 | 0.3230 | [0.7794, 0.8629] |
| **I4: Confidence-weighted fusion** | **82.27%** | **0.8206** | **0.8275** | 0.1208 | 0.2917 | **[0.7801, 0.8650]** |
| I5: Quality-aware fusion | 80.82% | 0.8053 | 0.8136 | **0.1031** | **0.2905** | [0.7639, 0.8502] |
| I6: Validation-optimised (`w_f=0.5`) | 82.16% | 0.8194 | 0.8265 | 0.1773 | 0.3230 | [0.7794, 0.8629] |
| Existing production (`fuse_emotion`) | 81.03% | 0.8079 | 0.8148 | — | — | — |

### 4.2 Complementarity Analysis (`970` pairs)
- **Both correct**: `364` | **Face-only correct**: `138` | **Voice-only correct**: `408` | **Both incorrect**: `60`
- **Agreement rate**: `41.55%` | **Disagreement rate**: `58.45%` (`567` clips)
- **Accuracy on disagreement clips**: F2 `24.34%`, H3 `71.96%`, **I4 `76.54%`**, I3/I6 `76.37%`, I5 `74.07%`
- **Diagnostic Oracle Upper Bound** (theoretical, not deployable): `93.81%`

### 4.3 Confidence Calibration (`calibration_results.json`)
- Validation-fitted temperatures: `face_logprob_T = 0.9590`, `voice_logit_T = 1.9687`.
- On H3 alone, temperature scaling improved ECE from `0.0977` to `0.0181` (`NLL: 0.6429 -> 0.5307`). However, applying asymmetric temperatures before fusion degraded fused ECE (`I4: 0.1208 -> 0.1644`, accuracy `82.27% -> 81.65%`), so uncalibrated fusion probabilities were retained.

---

## 5. Signal-Level Robustness & Concurrent Runtime (Phases I9 & I12)

### 5.1 Robustness (`tools/eval_multimodal_robustness.py`, 90-clip synthetic perturbations)
Across all 16 scenarios (`clean_baseline`, `face_blur`, `face_low_bright`, `face_occlusion`, `face_intermittent`, `face_removed`, `voice_noise_10db`, `voice_low_gain`, `voice_truncate_0.6s`, `voice_silent`, `voice_removed`, `face_stale`, `voice_stale`, `voice_invalid_probs`, `face_exception`, `both_unavailable`):
- **Invalid probability outputs**: `0` across all scenarios.
- **Missing-modality & stale fallback**: Removing or staling face fell back cleanly to voice (`78.89%` accuracy, `100%` coverage); removing, silencing, or staling voice fell back cleanly to face (`57.78%` accuracy, `100%` coverage); simultaneous unavailability returned an explicit `available=False`, `predicted_emotion=None` state (`0.0%` coverage, `0` fabricated Neutral predictions).

### 5.2 Concurrent Runtime (`tools/benchmark_multimodal_runtime.py`, 20 samples)
Hardware: `16` logical CPUs, `7.69 GB` RAM, `NVIDIA GeForce RTX 3050 Laptop GPU`.
- **1_facial_only_cpu**: `82.67 ms` (`12.10 FPS`), RSS `826.0 -> 978.9 MB`, `0` errors
- **2_voice_only_cpu**: `169.13 ms` (`RTF 0.0724`), RSS `978.9 -> 1002.6 MB`, `0` errors
- **3_voice_only_cuda**: `76.20 ms` (`RTF 0.0326`), peak VRAM `419.50 MB`, `0` errors
- **4_concurrent_face_cpu_voice_cuda** *(Recommended)*: Face `33.94 ms` (`29.46 FPS`), Voice `65.10 ms` (`RTF 0.0279`), Fusion `0.0611 ms`, RSS `1069.5 -> 1159.1 MB`, peak VRAM `426.82 MB`, `0` errors
- **5_concurrent_both_cpu**: Face `37.53 ms` (`26.64 FPS`), Voice `181.24 ms` (`RTF 0.0776`), Fusion `0.0388 ms`, RSS `1159.1 -> 1144.2 MB`, `0` errors

---

## 6. Automated Tests, Integration & Recommendations (Phases I13–I16)
- **Automated Tests**: `42 passed in 19.67s` across all 5 suites, including real-model F2/H3 inference and Flask `/api/voice-emotion` session isolation (`ENABLE_EXPERIMENTAL_FUSION = True` in test scope; default remains `False`).
- **Physical Webcam/Mic Smoke Test**: Pending manual execution via `tools/test_multimodal_live_manual.py`.
- **Recommended Provisional Strategy**: **I4 (`fusion_confidence_weighted`)** with explicit unavailability/staleness/quality guards (`fuse_canonical_emotions`), or **I5 (`fusion_quality_reliability`)** when prioritizing lowest calibration error (`ECE 0.1031`, `Brier 0.2905`) under degraded input conditions.
- **Limitations & Next Readiness**:
  1. Results are on acted CREMA-D audiovisual clips (`18` speakers), not spontaneous classroom ASD interaction.
  2. Production `camera.py` still uses a single global `state` dict when `ENABLE_EXPERIMENTAL_FUSION = False`; full multi-user deployment should migrate `camera.py` to per-session state.
  3. Downstream `engagement_score` / BKT / Thompson Sampling were preserved untouched; Experiment I confirms canonical emotion + availability states are ready for future engagement evaluation.
