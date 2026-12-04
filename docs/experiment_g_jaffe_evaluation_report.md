# Experiment G: Supplementary External Evaluation on JAFFE & Production Readiness

**Date**: 2026-11-27  
**Project**: ASD Adaptive Learning System  
**Production Model**: `model/emotion_model.h5` (unchanged, NOT replaced)  
**RAF-DB Status**: **Pending** (blocked by institutional email approval requirement)

---

## 1. JAFFE Dataset Provenance, Licence & Preparation

- **Official Source**: Zenodo Record `14974867` (`https://doi.org/10.5281/zenodo.14974867`)
  - `jaffe.zip`: `12,290,558` bytes, MD5 verified (`fe13f3302eb9968ef04367456f665436`)
  - `README_FIRST.txt`: `18,459` bytes, MD5 verified (`3d3e20343692832266cb094f0c54c5c0`)
- **Licence**: Non-commercial scientific research only; redistribution prohibited.
- **Required Citations**:
  1. Lyons, M. J., Kamachi, M., & Gyoba, J. (2020). *Coding Facial Expressions with Gabor Wavelets*. `arXiv:2009.05938`.
  2. Lyons, M. J. (2021). *"Excavating AI" Re-excavated: Debunking a Fallacious Account of the JAFFE Dataset*. `arXiv:2107.13998`.
- **4-Class Subset Mapping**: `AN → angry (30)`, `HA → happy (31)`, `NE → neutral (30)`, `SA → sad (31)`. Excluded `91` images (`SU`, `DI`, `FE`).
- **Final Manifest (`dataset/jaffe_eval/evaluation_manifest.csv`)**: **`122`** images across **`10`** Japanese female subjects (`KA, KL, KM, KR, MK, NA, NM, TM, UY, YM`).
- **Leakage & Duplicate Audit**: `0` exact SHA-256 overlaps with FER2013 or KDEF; `17` within-JAFFE `dHash ≤ 4` pairs correspond to repeated studio poses of the same subject.
- **Face Detection**: `122/122` (`100%`) detected by both OpenCV DNN (Protocol **G3-A**) and production Haar cascade (Protocol **G3-B**).

---

## 2. Zero-Shot JAFFE Evaluation Results (n = 122, 10 Subjects)

| Model | G3-A Acc | G3-A Bal Acc | G3-A Macro-F1 | G3-A 95% Cluster CI (Acc) | 10-Bin ECE | Brier | G3-B Haar E2E Acc |
|---|---:|---:|---:|---|---:|---:|---:|
| Production CNN | 58.20% | 57.80% | 0.5467 | [47.05%, 68.80%] | **0.1690** | **0.5304** | **63.93%** |
| `residual_cnn_sad_boost` | 54.10% | 53.71% | 0.4822 | [42.97%, 64.57%] | 0.2298 | 0.6098 | 57.38% |
| D2: `residual_cnn_l2` | 50.82% | 50.38% | 0.4607 | [39.34%, 62.81%] | 0.2252 | 0.6485 | 56.56% |
| E1: `kdef_residual_cnn_ft` | **63.93%** | **63.66%** | **0.6077** | [54.55%, 72.22%] | 0.2260 | 0.5518 | 59.84% |
| F1: `joint_fer_kdef_natural` | 50.82% | 50.48% | 0.4582 | [39.34%, 62.81%] | 0.2716 | 0.6630 | 57.38% |
| **F2: `joint_fer_kdef_75_25`** | **60.66%** | **60.43%** | **0.5866** | [46.60%, 74.17%] | 0.2241 | 0.5479 | **59.84%** |
| F3: `joint_fer_kdef_50_50` | 58.20% | 57.90% | 0.5308 | [48.78%, 67.21%] | 0.2289 | 0.5870 | 59.02% |

### Paired Subject-Level Bootstrap & McNemar Comparisons (G3-A)

- **F2 vs. D2 (`residual_cnn_l2`)**: `+9.84%` accuracy (`95% CI [-1.67%, +22.76%]`), Macro-F1 `95% CI [+0.0020, +0.2718]`, McNemar `p = 0.0290` (`19` F2-only right vs `7` D2-only right) — **statistically significant improvement over D2**.
- **F2 vs. Production CNN**: `+2.46%` accuracy (`95% CI [-6.61%, +10.84%]`), McNemar `p = 0.6291` — **not statistically significant** on `n=122`.
- **F3 vs. D2**: `+7.38%` accuracy (`95% CI [+0.83%, +13.93%]`), McNemar `p = 0.0490`.
- **F3 vs. Production CNN**: `0.00%` difference, McNemar `p = 1.0000`.

### Error & Confidence Analysis (F2 on JAFFE G3-A)
- **Angry recall collapsed to `0.2000`** (`6/30` correct; `13` misclassified as Neutral, `11` as Sad), while Happy (`0.7419`), Neutral (`0.7333`), and Sad (`0.7419`) were balanced.
- Higher confidence correlated with correctness: at threshold `≥0.80` (`54.1%` coverage, `66/122`), F2 achieved **`80.30%`** accuracy (vs `60.66%` overall).

---

## 3. Cross-Dataset Comparison (FER2013 + KDEF + JAFFE)

See [experiment_g_comparison.md](file:///d:/projects/ASD-main/model/experiment_g/experiment_g_comparison.md):
- **F2 (`joint_fer_kdef_75_25`)** leads overall cross-domain balance: **74.31%** FER2013 (Dev), **93.73%** KDEF (Dev), **60.66%** JAFFE G3-A (Ext), **76.23%** equal-domain mean accuracy, **0.7498** equal-domain mean Macro-F1.
- **85% Target**: Achieved **only on KDEF** (`93.73%–94.93%`); **not** achieved on FER2013 (`74.31%`), JAFFE (`60.66%` / `63.93%`), or equal-domain mean (`76.23%`).

---

## 4. Latency & Production Pipeline Benchmarks

From [latency_benchmark.json](file:///d:/projects/ASD-main/model/experiment_g/latency_benchmark.json) and [production_pipeline_benchmark.json](file:///d:/projects/ASD-main/model/experiment_g/production_pipeline_benchmark.json) (`Windows 10, Intel64 CPU, TF 2.13.1, OpenCV 4.11.0, batch=1, 200 iters`):

- **Model-Only CPU Latency** (all `< 25 ms` target):
  - Production CNN: `15.18 ms` mean (`15.02 ms` p50, `16.51 ms` p95, `17.65 ms` p99, `65.9 FPS`)
  - D2: `15.96 ms` mean (`15.76 ms` p50, `17.96 ms` p95)
  - **F2**: **`15.25 ms`** mean (`15.07 ms` p50, `16.81 ms` p95, `17.68 ms` p99, `65.6 FPS`)
  - F3: `15.51 ms` mean (`15.38 ms` p50, `17.17 ms` p95)
- **End-to-End Pipeline (F2, 100 iters)**: `30.66 ms` mean (`24.50 ms` p95) — decode `0.57 ms` + Haar detection `13.15 ms` + crop/preprocess `0.20 ms` + inference/response `16.74 ms`.

---

## 5. Limitations & Deployment Recommendation

- **JAFFE Limitations**: Only `122` posed images from `10` Japanese female subjects in a lab setting; wide cluster CIs (`[46.6%, 74.2%]`); not a substitute for RAF-DB or ASD learner validation.
- **Recommendation**: **Retain F2 (`joint_fer_kdef_75_25`) as the provisional deployment candidate** (passes all 32 automated tests, `15.25 ms` CPU inference, best cross-domain balance, significant gain over D2 on JAFFE). Do **not** promote to production until:
  1. Physical webcam smoke test ([test_webcam_emotion_manual.py](file:///d:/projects/ASD-main/tools/test_webcam_emotion_manual.py)) is completed locally, and
  2. **RAF-DB** external evaluation is completed once institutional access is approved.
