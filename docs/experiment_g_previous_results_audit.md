# Experiment G — Phase G0: Previous Results & Checkpoint Audit

**Date**: 2026-11-27  
**Purpose**: Resolve discrepancies across Experiments D, E, and F before external evaluation, record exact checkpoint SHA-256 hashes, and correct unsupported overfitting interpretations.

---

## 1. Exact Checkpoint Identities (Verified Read-Only)

| Model | Path | Size (bytes) | SHA-256 |
|---|---|---:|---|
| Production CNN | `model/emotion_model.h5` | 11,181,984 | `56660ce57f1bac0efbf761430ac5d52973525780d6816c69b814fefde303baa9` |
| `residual_cnn_sad_boost` | `model/experiment_residual_cnn_sad_boost/residual_cnn_sad_boost_best.h5` | 11,179,176 | `549590e8ce7f548859eb90f56e06bad655129c01d2878ffc3f44998356fc2276` |
| D2: `residual_cnn_l2` | `model/experiment_residual_cnn_l2/residual_cnn_l2_best.h5` | 11,182,152 | `cfd6bd19001d19bcbb234b453692635065b926b866fedf90ac10f3fd8034a337` |
| E1: `kdef_residual_cnn_ft` | `model/experiment_e_kdef/kdef_residual_cnn_ft_best.h5` | 11,182,152 | `901fb33a72b7d665629652d40a86a51b04bc3fba9cb2d1a72def1a1faebce49d` |
| F1: `joint_fer_kdef_natural` | `model/experiment_f/joint_fer_kdef_natural/best_model.h5` | 11,182,152 | `c05303ced9c6602c95543383f6c12ae67b84a30edd51ecc94cfd255c3afba2ef` |
| F2: `joint_fer_kdef_75_25` | `model/experiment_f/joint_fer_kdef_75_25/best_model.h5` | 11,182,152 | `5f332d5a9233af6b926a71a8a1e68d72acd218519ba63746f990d3cca183a782` |
| F3: `joint_fer_kdef_50_50` | `model/experiment_f/joint_fer_kdef_50_50/best_model.h5` | 11,182,152 | `af606022716d1426e2073059cc118a53a3cd965c3f35cd1821ad40885968f35f` |

---

## 2. Resolution of Discrepancies

### Discrepancy 1: F2 KDEF Accuracy (`92.84%` vs `93.73%`) — **RESOLVED**
- **Cause**: Difference in OpenCV resize/grayscale order between `training/train_experiment_f.py` and `benchmark_f.py` (which matches `backend/emotion_engine.py`'s `preprocess_face()`):
  - `train_experiment_f.py` (`load_kdef_split()`): `cv2.imread(p, cv2.IMREAD_GRAYSCALE)` → `cv2.resize(..., (48, 48))` = **`92.84%`** (`311/335`, Macro-F1 `0.9280`).
  - `benchmark_f.py` / `preprocess_face()`: `cv2.imread(p)` (BGR) → `cv2.resize(..., (48, 48))` → `cv2.cvtColor(BGR2GRAY)` = **`93.73%`** (`314/335`, Macro-F1 `0.9373`).
- **Standard**: `93.73%` (`314/335`) reflects the actual production `preprocess_face()` pipeline. Both values are 100% reproducible.

### Discrepancy 2: E1 FER2013 Accuracy (`61.55%` vs `62.66%`) — **RESOLVED**
- **Cause**: In `training/train_experiment_e_kdef.py`, `run_residual_kdef_finetune()` ran all 45 epochs without triggering `EarlyStopping` (`patience=10`) and evaluated the end-of-epoch-45 in-memory `model` (`61.55%`) rather than reloading the saved `ModelCheckpoint` file `kdef_residual_cnn_ft_best.h5`.
- **Reproducible Checkpoint Result**: Evaluating `model/experiment_e_kdef/kdef_residual_cnn_ft_best.h5` directly yields **`62.66%`** (`3,266/5,212`, Macro-F1 `0.6003`) under both preprocessing orders (since FER2013 images are already 48×48 grayscale).

### Discrepancy 3: Production CNN Macro-F1 (`0.7200` vs `0.7170`) — **RESOLVED**
- **Cause**: `eval_reports/facial_emotion_classification_report.txt` used `sklearn.metrics.classification_report(..., digits=2)` (default), which rounded `0.7170` to `0.72`.
- **Exact Value**: Recalculation from `eval_reports/facial_emotion_predictions.csv` and `benchmark_f.py` confirms **`0.7170`** (`digits=4`).

### Discrepancy 4: D2 Label Smoothing Verification — **CONFIRMED**
- Verified in `training/train_experiment_d.py` and `model/experiment_residual_cnn_l2/residual_cnn_l2_results.json`: D2 (`residual_cnn_l2`) used `CategoricalCrossentropy(label_smoothing=0.05)`, matching Experiment F.

---

## 3. Correction of Overfitting Interpretation

- In Experiment F, comparing **combined-domain training accuracy** (e.g., `88.52%` in F3, where 50% of training batches are studio-quality KDEF images) against **FER2013-only validation accuracy** (`72.20%`) is **not** valid evidence of KDEF-specific overfitting, because the two metrics are computed on different domain distributions.
- The valid domain-matched comparison is per-dataset validation progression:
  - **FER2013 Val**: F1 `73.28%` (`0.7116` F1) → F2 `72.40%` (`0.7029` F1) → F3 `72.20%` (`0.6991` F1).
  - **KDEF Val**: F1 `96.86%` (`0.9685` F1) → F2 `98.43%` (`0.9841` F1) → F3 `98.95%` (`0.9895` F1).
  - Increasing KDEF sampling from `6.6%` → `50%` traded `-1.08%` on FER2013 validation (`-1.08%` on FER2013 dev eval) for `+2.09%` on KDEF validation (`+0.90%` on KDEF dev eval).
