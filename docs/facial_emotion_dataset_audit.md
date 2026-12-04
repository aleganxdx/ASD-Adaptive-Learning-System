# Facial Emotion Dataset Audit Report

**Date**: 2026-11-25  
**Dataset**: FER2013 (4-class subset)  
**Auditor**: Automated audit script (`tools/dataset_audit.py`)

## Dataset Source and License

- **Source**: FER2013 (Facial Expression Recognition 2013)
- **Original Authors**: Pierre-Luc Carrier, Aaron Courville
- **Platform**: Originally hosted on Kaggle
- **License**: Custom academic license; free for research and educational use
- **Classes Used**: 4 of 7 original classes (Angry, Happy, Neutral, Sad)
- **Excluded Classes**: Disgust, Fear, Surprise (not used in this project)

> [!IMPORTANT]
> FER2013 is a general-purpose facial expression dataset collected from internet images. It does **not** include ASD-specific emotion expression patterns. Any emotion recognition results should not be claimed as clinically valid for ASD populations.

## Dataset Structure

```
dataset/
├── train/
│   ├── angry/     (3,995 images)
│   ├── happy/     (7,215 images)
│   ├── neutral/   (4,965 images)
│   └── sad/       (4,830 images)
│   Total: 21,005 images
│
├── test/
│   ├── angry/     (958 images)
│   ├── happy/     (1,774 images)
│   ├── neutral/   (1,233 images)
│   └── sad/       (1,247 images)
│   Total: 5,212 images
│
└── train_clean/
    ├── angry/     (3,783 images)
    ├── happy/     (7,032 images)
    ├── neutral/   (4,826 images)
    └── sad/       (4,682 images)
    Total: 20,323 images
```

## Audit Findings

### 1. Class Imbalance

| Class   | Train  | Test  | Train % | Imbalance Ratio |
|---------|--------|-------|---------|-----------------|
| Happy   | 7,215  | 1,774 | 34.4%   | 1.00 (max)      |
| Neutral | 4,965  | 1,233 | 23.6%   | 0.69            |
| Sad     | 4,830  | 1,247 | 23.0%   | 0.67            |
| Angry   | 3,995  | 958   | 19.0%   | 0.55            |

> [!WARNING]
> The Happy class has ~1.8× more samples than Angry. Without mitigation (class-weighted loss or balanced sampling), models will be biased toward Happy predictions.

### 2. Data Leakage — Train/Test Overlap

The existing cleanup tool (`tools/clean_facial_dataset.py`) identified:
- **Train-test overlap**: Images with identical SHA-256 hashes appearing in both train and test sets
- **Within-train duplicates**: Multiple copies of the same image within the training set
- **Conflicting labels**: Same image hash appearing under different emotion class folders

The `train_clean` directory was created by excluding:
- All training images that also appear in the test set
- All images with conflicting class labels across folders
- Redundant duplicate copies (keeping only one per unique image)

### 3. Image Properties

- **Resolution**: Primarily 48×48 pixels (FER2013 standard)
- **Format**: JPEG (.jpg)
- **Color**: Grayscale (stored as 3-channel but effectively grayscale)
- **File sizes**: ~1-2 KB per image

### 4. Subject Independence

FER2013 does not provide subject identity metadata. Subject-independent train/test splitting is **not possible** without face re-identification, which is beyond the scope of this project. This means:

- The same person may appear in both train and test sets under different expressions
- This can inflate test accuracy beyond what would be expected on truly unseen subjects

### 5. Test Set Contamination

> [!CAUTION]
> The existing 5,212-sample test set has been used repeatedly for model evaluation and selection across multiple training iterations. Its results must be treated as **development metrics**, NOT as an independent final evaluation.

Previous evaluation results on this test set:
| Model Version | Accuracy | Date |
|---|---|---|
| Original model | 61.80% | 2026-10-25 |
| Improved (current production) | 73.43% | 2026-10-25 |

## Recommendations

1. **Use `train_clean` for training** — it removes train-test overlaps and conflicting labels
2. **Apply class-weighted loss** to mitigate the Happy class imbalance
3. **Treat test set results as development metrics** — the test set has been used for model selection
4. **Obtain an independent test set** for final evaluation (e.g., RAF-DB or AffectNet subset)
5. **Do not claim clinical validity** for ASD emotion recognition from FER2013

## Files Generated

| File | Description |
|---|---|
| `dataset/audit/dataset_audit_report.csv` | Per-image audit with flags for duplicates, overlap, corruption |
| `dataset/audit/dataset_audit_summary.json` | Aggregate audit statistics |
| `dataset/train_clean_audit.csv` | Existing cleanup audit from `tools/clean_facial_dataset.py` |

## Original Data Preservation

> [!NOTE]
> No original dataset files were modified or deleted. All audit results are stored in `dataset/audit/`. The `train_clean` directory is a separate copy created by the cleanup tool.
