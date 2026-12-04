# Facial Emotion Training Methodology

**Last Updated**: 2026-11-25  
**Project**: ASD Adaptive Learning System

## Overview

This document describes the training methodology for the four-class facial emotion recognition model used in the ASD Adaptive Learning System. The model classifies webcam face crops into four emotions: **Angry**, **Happy**, **Neutral**, and **Sad**.

## Model Architectures

### Baseline: Custom Residual CNN

The existing production model is a custom residual CNN trained from scratch on FER2013 (4-class subset).

**Architecture Details:**
- Input: 48×48×1 (grayscale)
- Initial Conv2D (32 filters, 3×3) → BatchNorm → ReLU
- 3 Residual Blocks with MaxPooling:
  - Block 1: 32 filters, SpatialDropout2D(0.08)
  - Block 2: 64 filters, SpatialDropout2D(0.12)
  - Block 3: 128 filters, SpatialDropout2D(0.18)
- Final Residual Block: 192 filters, SpatialDropout2D(0.20)
- GlobalAveragePooling2D
- Dense(128, ReLU) → Dropout(0.35)
- Dense(4, softmax)
- **Total Parameters**: ~913K (3.48 MB)

### Experiment: MobileNetV2

Transfer learning from ImageNet-pretrained MobileNetV2 (alpha=0.5 for smaller variant).

- Input: 96×96×3 (RGB)
- MobileNetV2 backbone (first 100 layers frozen)
- GlobalAveragePooling2D
- Dense(128, ReLU) → Dropout(0.4)
- Dense(4, softmax)

### Experiment: EfficientNetB0

Transfer learning from ImageNet-pretrained EfficientNetB0.

- Input: 96×96×3 (RGB)
- EfficientNetB0 backbone (first 200 layers frozen)
- GlobalAveragePooling2D
- Dense(128, ReLU) → Dropout(0.4)
- Dense(4, softmax)

## Training Configuration

### Data Preparation

1. **Training data**: `dataset/train_clean/` (cleaned, no train-test overlaps or conflicting labels)
2. **Validation**: 15% stratified split from training data (via `ImageDataGenerator.validation_split`)
3. **Test**: `dataset/test/` (5,212 images, reserved for development evaluation only)

### Data Augmentation

Conservative augmentations that preserve facial expression information:

| Augmentation | Value | Rationale |
|---|---|---|
| Rotation | ±12° | Small head tilts; larger rotations could change expression perception |
| Width/Height Shift | ±8% | Simulates slight misalignment in face detection |
| Horizontal Flip | Yes | Faces are roughly symmetric for emotion |
| Zoom | ±8% | Simulates distance variation |
| Brightness | 0.85–1.15 | Simulates lighting variation |
| Shear | ±3° | Minor perspective variation |

> [!WARNING]
> Aggressive augmentation (large rotations, vertical flips, heavy color jitter) is avoided because it can alter or destroy the facial expression cues that define the emotion class.

### Class Imbalance Mitigation

- **Class-weighted loss**: `sklearn.utils.class_weight.compute_class_weight("balanced")` automatically assigns higher weight to underrepresented classes
- **Label smoothing**: 0.05 (reduces overconfidence, improves calibration)

### Optimization

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Initial Learning Rate | 3×10⁻⁴ |
| LR Schedule | ReduceLROnPlateau (factor=0.5, patience=5, min_lr=1×10⁻⁶) |
| Loss | CategoricalCrossentropy with label smoothing (0.05) |
| Batch Size | 64 |
| Max Epochs | 60 |
| Early Stopping | patience=12, monitor=val_loss, restore_best_weights=True |
| Checkpoint | Save best model by val_loss |

### Reproducibility

- **Random seed**: 20261125 (fixed for Python, NumPy, TensorFlow)
- **PYTHONHASHSEED**: Set to seed value
- **Deterministic operations**: Not fully guaranteed by TensorFlow on GPU, but seed provides approximate reproducibility

## Evaluation Methodology

### Metrics Computed

For every model candidate:
- Overall accuracy
- Macro precision, recall, F1
- Per-class precision, recall, F1
- Confusion matrix
- Training/validation loss and accuracy curves

### Evaluation Protocol

1. **Validation metrics**: Used for model selection (early stopping, checkpoint selection)
2. **Test set metrics**: Reported as "development metrics" because the test set has been used in previous iterations
3. **Independent test**: Not available — recommended to obtain RAF-DB or AffectNet subset for final evaluation

> [!CAUTION]
> The existing test set (5,212 samples) has influenced previous model development. Results on this set should NOT be presented as independent test results in academic work. They are **development metrics** that informed model selection.

## Production Integration

### Preprocessing Pipeline

The production inference pipeline in `backend/emotion_engine.py`:
1. Receives a BGR color face ROI from the camera pipeline
2. Resizes to model's expected input size (dynamically detected from loaded model)
3. Converts to grayscale (1-channel) or RGB (3-channel) based on model's input shape
4. Normalizes pixel values to [0, 1] by dividing by 255.0
5. Reshapes to (1, H, W, C) for single-sample batch inference

### Model Loading

- Model loaded at import time (singleton pattern)
- Warm-up inference performed to compile the TensorFlow graph
- Model path configurable via `EMOTION_MODEL_PATH` environment variable
- Default path: `model/emotion_model.h5`

### Inference

- Uses direct model `__call__` instead of `model.predict()` for ~3-5× faster single-sample inference
- Temperature scaling available (default: 1.0, no rescaling)
- Minimum confidence threshold: 0.25 (predictions below this return None)

## Hardware Constraints

- **Target**: Windows PC with NVIDIA RTX 3050 (8 GB VRAM)
- **System RAM**: 8 GB
- **Considerations**: 
  - MobileNetV2 alpha=0.5 chosen over full MobileNetV2 to reduce memory usage
  - Batch size of 64 chosen to fit within GPU memory
  - Models saved in H5 format (~10-11 MB)

## Limitations

1. **Dataset**: FER2013 is a general-purpose facial expression dataset, not specific to ASD populations
2. **Subject independence**: Cannot guarantee subject-independent evaluation without identity metadata
3. **Test set contamination**: The existing test set has been used for iterative model development
4. **Expression variability**: ASD individuals may express emotions differently from neurotypical populations
5. **Lighting and angle**: Training data primarily frontal faces; real webcam usage involves more variation
6. **Resolution**: FER2013 images are 48×48 — very low resolution compared to modern webcam captures

## Reproduction Commands

```bash
# 1. Run dataset audit
python tools/dataset_audit.py

# 2. Train residual CNN baseline (on cleaned data)
python training/train_improved.py --arch residual_cnn --train-dir dataset/train_clean

# 3. Train MobileNetV2 experiment
python training/train_improved.py --arch mobilenetv2 --train-dir dataset/train_clean

# 4. Train EfficientNetB0 experiment
python training/train_improved.py --arch efficientnetb0 --train-dir dataset/train_clean

# 5. Compare all experiments
python training/compare_models.py

# 6. Run test suite
python -m pytest tools/test_facial_emotion_model.py -v

# 7. Evaluate production model on test set
python tools/eval_facial_emotion.py --dataset dataset/test
```
