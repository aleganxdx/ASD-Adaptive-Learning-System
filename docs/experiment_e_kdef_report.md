# Experiment E Report: KDEF Subject-Independent Dataset Integration & Evaluation

**Date**: 2026-11-26  
**Project**: ASD Adaptive Learning System  
**Production Model**: `model/emotion_model.h5` (preserved, NOT replaced)

---

## 1. Motivation for Changing Datasets

Previous experiments (A–D) on FER2013 established that:
1. Even with L2 regularisation and Sad-boost class weights (`residual_cnn_l2`: **74.46%** accuracy, **0.7285** Macro-F1), FER2013's ~20–30% human label noise, 48×48 low resolution, and lack of subject IDs cap generalization.
2. Microsoft FERPlus (`fer2013new.csv`) was verified locally (`35,887` rows), but the paired `fer2013.csv` image file on the 2013 Kaggle competition page was inaccessible without competition-gated download.
3. **KDEF (Karolinska Directed Emotional Faces)** provides studio-quality, high-resolution color photographs with explicit **subject IDs** (`70` subjects: `35` female, `35` male), allowing **strict subject-independent evaluation**.

---

## 2. KDEF Dataset Description & Source

- **Official Source**: `https://www.kdef.se` (`KDEF_and_AKDEF.zip`)
- **Citation**: Lundqvist, D., Flykt, A., & Öhman, A. (1998). *The Karolinska Directed Emotional Faces - KDEF*, Department of Clinical Neuroscience, Psychology section, Karolinska Institutet, ISBN 91-630-7164-9.
- **License**: Non-commercial academic research and educational use only; no redistribution.
- **Excluded Material**: `AKDEF` (averaged morphed faces) were excluded so all training and evaluation uses real individual photographs.

---

## 3. Annotation Mapping, Face Cropping & Splitting Methodology

Implemented in `tools/prepare_kdef_dataset.py` (fixed `SEED = 20261125`):
- **Filename Parsing**: `[AB][FM]\d{2}(AF|AN|DI|HA|NE|SA|SU)(S|HL|HR|FL|FR)\.JPG`
- **4-Class Mapping**:
  - `AN` → `angry`
  - `HA` → `happy`
  - `NE` → `neutral`
  - `SA` → `sad`
  - Excluded: `AF` (Afraid), `DI` (Disgusted), `SU` (Surprised)
- **Viewing Angles**: Retained frontal (`S`) and ±45° (`HL`, `HR`); excluded 90° profiles (`FL`, `FR`).
- **Face Cropping**: All retained images were cropped using the project's OpenCV DNN face detector (`backend/models/face_detector.caffemodel`) to match production webcam ROI framing.
- **Subject-Independent, Gender-Stratified Split**:
  - **Train**: 48 subjects (24 F, 24 M) → **1,151 images** (`288, 288, 287, 288`)
  - **Val**: 8 subjects (4 F, 4 M) → **191 images** (`48, 48, 47, 48`)
  - **Test**: 14 subjects (7 F, 7 M) → **335 images** (`84, 84, 84, 83`) — genuinely held-out, zero subject overlap.

### Preparation Audit Summary (`dataset/kdef_clean/kdef_audit_summary.json`)
- Raw scanned: `4,900`
- Excluded (non-target expressions): `2,099`
- Excluded (90° profile angles): `1,120`
- Excluded (no face detected): `2`
- Excluded (unrecognized filenames): `2`
- Retained: **`1,677`** (`100%` cropped by DNN detector, `0` duplicates)

---

## 4. Controlled Experiments & Results

### A. Zero-Shot Cross-Dataset Evaluation on KDEF Held-Out Test (n = 335, 14 unseen subjects)

| Model (Trained on FER2013) | KDEF Test Acc | KDEF Macro-F1 | Angry Rec | Happy Rec | Neutral Rec | Sad Rec |
|---|---|---|---|---|---|---|
| `production_cnn` (`emotion_model.h5`) | 74.33% | 0.7090 | 0.8571 | 0.9881 | 0.2143 | 0.9157 |
| `residual_cnn_sad_boost` | 68.66% | 0.6635 | 0.5714 | 0.9762 | 0.2024 | 1.0000 |
| `residual_cnn_l2` (Best D2) | 71.64% | 0.6821 | 0.7619 | 0.9881 | 0.1786 | 0.9398 |
| `mobilenetv2_stage2` | 51.34% | 0.4586 | 0.1310 | 0.8690 | 0.1071 | 0.9518 |

**Key Finding**: FER2013-trained models achieved near-perfect **Happy** recall (`97.6%–98.8%`) on KDEF, but **Neutral** collapsed to `17.9%–21.4%` recall (`50–66` Neutral portraits misclassified as Sad) due to FER2013's noisy Neutral/Sad boundary and `sad_boost` weighting.

### B. Controlled KDEF Training Experiments (`training/train_experiment_e_kdef.py`)

| Model | Input | Params | Size | Mean Latency | KDEF Test Acc | KDEF Macro-F1 | FER2013 Cross-Eval |
|---|---|---|---|---|---|---|---|
| **E1: `kdef_residual_cnn_ft`** | 48×48×1 | 913,188 | 10.66 MB | **16.24 ms** | **93.73%** | **0.9369** | **61.55%** |
| **E2: `kdef_mobilenetv2`** | 96×96×3 | 2,422,468 | 24.90 MB | 51.04 ms | 90.15% | 0.9018 | 26.96% |

### Per-Class Classification Report — `kdef_residual_cnn_ft` (KDEF Held-Out Test, n = 335)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Angry | 0.8953 | 0.9167 | 0.9059 | 84 |
| Happy | 1.0000 | 1.0000 | 1.0000 | 84 |
| Neutral | 0.9419 | 0.9643 | 0.9529 | 84 |
| Sad | 0.9114 | 0.8675 | 0.8889 | 83 |
| **Macro Avg** | **0.9372** | **0.9371** | **0.9369** | **335** |

Confusion Matrix (`rows=true, cols=pred` `[Angry, Happy, Neutral, Sad]`):
```text
[[77  0  2  5]
 [ 0 84  0  0]
 [ 1  0 81  2]
 [ 8  0  3 72]]
```

---

## 5. Limitations & Domain Trade-Off

1. **Studio vs. Real-World Conditions**: KDEF is a controlled, studio-lit adult portrait dataset. Achieving `93.73%` on KDEF does **not** guarantee `93.73%` on uncontrolled webcam lighting or children's faces.
2. **Catastrophic Forgetting on FER2013**: Fine-tuning solely on KDEF improved KDEF accuracy from `71.64% → 93.73%`, but dropped FER2013 dev accuracy from `74.46% → 61.55%` (for `kdef_residual_cnn_ft`) and `26.96%` (for `kdef_mobilenetv2`).
3. **ASD Validity**: Neither FER2013 nor KDEF contains ASD-specific facial expression data; clinical validity for ASD populations cannot be claimed from these datasets.

---

## 6. Recommended Next Step

- **Joint Multi-Dataset Training (`FER2013 train_clean + KDEF train`)**: Mix `dataset/kdef_clean/train` (upsampled or weighted) with `dataset/train_clean` when training `residual_cnn_l2` so the model achieves **both** high studio/webcam precision (`~90%+` on KDEF) **and** strong in-the-wild robustness (`~74%+` on FER2013) without catastrophic forgetting.
- **Production Model**: Keep `model/emotion_model.h5` unchanged until a jointly trained model outperforms `74.46%` on FER2013 AND `85%+` on KDEF held-out subjects.
