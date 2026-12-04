# Facial Emotion Model Comparison Report

Generated: 2026-11-26 16:05:11

## Important Notes

- The test set (5,212 samples from `dataset/test/`) has been used in previous model iterations.
- Results below are **development metrics**, NOT independent test results.
- For a true independent evaluation, a new unseen dataset is required.

## Comparison Table

| Model | Accuracy | Macro-F1 | Angry Recall | Happy Recall | Neutral Recall | Sad Recall |
|---|---|---|---|---|---|---|
| baseline (pre-improvement) | 73.43% | 0.72 | 0.69 | 0.87 | 0.65 | 0.66 |
| mobilenetv2_stage1 | 54.89% | 0.5319 | 0.4238 | 0.5953 | 0.708 | 0.4218 |
| mobilenetv2_stage2 | 67.57% | 0.6536 | 0.5908 | 0.8337 | 0.6667 | 0.5253 |
| residual_cnn | 72.77% | 0.71 | 0.7213 | 0.8489 | 0.7388 | 0.5493 |
| residual_cnn_clean_aug | 72.76% | 0.7123 | 0.6722 | 0.8348 | 0.7186 | 0.6263 |
| residual_cnn_l2 | 74.46% | 0.7285 | 0.6848 | 0.867 | 0.6959 | 0.6648 |
| residual_cnn_l2_mixup | 73.18% | 0.7115 | 0.6514 | 0.8782 | 0.764 | 0.5533 |
| residual_cnn_l2_w2 | 73.1% | 0.7164 | 0.6534 | 0.8331 | 0.6545 | 0.7209 |
| residual_cnn_sad_boost | 73.7% | 0.7201 | 0.6649 | 0.867 | 0.6796 | 0.664 |
| se_residual_cnn | 73.04% | 0.7134 | 0.6514 | 0.8563 | 0.6959 | 0.6464 |

## Detailed Results

### mobilenetv2_stage1

- **Train directory**: D:\projects\ASD-main\dataset\train_clean
- **Epochs run**: 12
- **Best epoch**: 10
- **Batch size**: 64
- **Learning rate**: 0.001
- **Dropout**: ?
- **Label smoothing**: ?
- **Class weights**: Yes
- **Data augmentation**: Yes

**Test set accuracy**: 54.89%
**Macro F1**: 0.5319

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.4603 | 0.4238 | 0.4413 | 958 |
| happy | 0.7725 | 0.5953 | 0.6724 | 1774 |
| neutral | 0.4475 | 0.7080 | 0.5484 | 1233 |
| sad | 0.5198 | 0.4218 | 0.4657 | 1247 |

### mobilenetv2_stage2

- **Train directory**: D:\projects\ASD-main\dataset\train_clean
- **Epochs run**: 16
- **Best epoch**: 9
- **Batch size**: 64
- **Learning rate**: 0.0001
- **Dropout**: ?
- **Label smoothing**: ?
- **Class weights**: Yes
- **Data augmentation**: Yes

**Test set accuracy**: 67.57%
**Macro F1**: 0.6536

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.6093 | 0.5908 | 0.5999 | 958 |
| happy | 0.8554 | 0.8337 | 0.8444 | 1774 |
| neutral | 0.5700 | 0.6667 | 0.6146 | 1233 |
| sad | 0.5890 | 0.5253 | 0.5553 | 1247 |

### residual_cnn

- **Train directory**: D:\projects\ASD-main\dataset\train_clean
- **Epochs run**: 60
- **Best epoch**: 52
- **Batch size**: 64
- **Learning rate**: 0.0003
- **Dropout**: 0.35
- **Label smoothing**: 0.05
- **Class weights**: Yes
- **Data augmentation**: Yes

**Test set accuracy**: 72.77%
**Macro F1**: 0.7100

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.6446 | 0.7213 | 0.6808 | 958 |
| happy | 0.9245 | 0.8489 | 0.8851 | 1774 |
| neutral | 0.5986 | 0.7388 | 0.6613 | 1233 |
| sad | 0.6926 | 0.5493 | 0.6127 | 1247 |

### residual_cnn_clean_aug

- **Train directory**: D:\projects\ASD-main\dataset\train_clean
- **Epochs run**: 45
- **Best epoch**: 44
- **Batch size**: 64
- **Learning rate**: 0.0005
- **Dropout**: ?
- **Label smoothing**: ?
- **Class weights**: Yes
- **Data augmentation**: Yes

**Test set accuracy**: 72.76%
**Macro F1**: 0.7123

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.6815 | 0.6722 | 0.6768 | 958 |
| happy | 0.9256 | 0.8348 | 0.8779 | 1774 |
| neutral | 0.6157 | 0.7186 | 0.6632 | 1233 |
| sad | 0.6360 | 0.6263 | 0.6311 | 1247 |

### residual_cnn_l2

- **Train directory**: D:\projects\ASD-main\dataset\train_clean
- **Epochs run**: 55
- **Best epoch**: 55
- **Batch size**: 64
- **Learning rate**: 0.0005
- **Dropout**: 0.35
- **Label smoothing**: 0.05
- **Class weights**: Yes
- **Data augmentation**: Yes

**Test set accuracy**: 74.46%
**Macro F1**: 0.7285

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.7100 | 0.6848 | 0.6971 | 958 |
| happy | 0.9117 | 0.8670 | 0.8888 | 1774 |
| neutral | 0.6495 | 0.6959 | 0.6719 | 1233 |
| sad | 0.6477 | 0.6648 | 0.6561 | 1247 |

### residual_cnn_l2_mixup

- **Train directory**: D:\projects\ASD-main\dataset\train_clean
- **Epochs run**: 55
- **Best epoch**: 54
- **Batch size**: 64
- **Learning rate**: 0.0005
- **Dropout**: 0.35
- **Label smoothing**: 0.05
- **Class weights**: Yes
- **Data augmentation**: Yes

**Test set accuracy**: 73.18%
**Macro F1**: 0.7115

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.7091 | 0.6514 | 0.6790 | 958 |
| happy | 0.8959 | 0.8782 | 0.8870 | 1774 |
| neutral | 0.6015 | 0.7640 | 0.6731 | 1233 |
| sad | 0.6719 | 0.5533 | 0.6069 | 1247 |

### residual_cnn_l2_w2

- **Train directory**: D:\projects\ASD-main\dataset\train_clean
- **Epochs run**: 55
- **Best epoch**: 54
- **Batch size**: 64
- **Learning rate**: 0.0005
- **Dropout**: 0.35
- **Label smoothing**: 0.05
- **Class weights**: Yes
- **Data augmentation**: Yes

**Test set accuracy**: 73.10%
**Macro F1**: 0.7164

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.6994 | 0.6534 | 0.6757 | 958 |
| happy | 0.9301 | 0.8331 | 0.8790 | 1774 |
| neutral | 0.6642 | 0.6545 | 0.6593 | 1233 |
| sad | 0.5942 | 0.7209 | 0.6514 | 1247 |

### residual_cnn_sad_boost

- **Train directory**: D:\projects\ASD-main\dataset\train_clean
- **Epochs run**: 55
- **Best epoch**: 55
- **Batch size**: 64
- **Learning rate**: 0.0005
- **Dropout**: ?
- **Label smoothing**: ?
- **Class weights**: Yes
- **Data augmentation**: Yes

**Test set accuracy**: 73.70%
**Macro F1**: 0.7201

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.7117 | 0.6649 | 0.6875 | 958 |
| happy | 0.9221 | 0.8670 | 0.8937 | 1774 |
| neutral | 0.6348 | 0.6796 | 0.6565 | 1233 |
| sad | 0.6230 | 0.6640 | 0.6429 | 1247 |

### se_residual_cnn

- **Train directory**: D:\projects\ASD-main\dataset\train_clean
- **Epochs run**: 55
- **Best epoch**: 52
- **Batch size**: 64
- **Learning rate**: 0.0005
- **Dropout**: 0.35
- **Label smoothing**: 0.05
- **Class weights**: Yes
- **Data augmentation**: Yes

**Test set accuracy**: 73.04%
**Macro F1**: 0.7134

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.6972 | 0.6514 | 0.6735 | 958 |
| happy | 0.9228 | 0.8563 | 0.8883 | 1774 |
| neutral | 0.6213 | 0.6959 | 0.6565 | 1233 |
| sad | 0.6248 | 0.6464 | 0.6354 | 1247 |

## Recommendation

Best model by Macro-F1: **residual_cnn_l2** (F1=0.7285, Accuracy=74.46%)

Before replacing the production model, verify:
1. Input preprocessing compatibility with emotion_engine.py
2. Four output classes retain correct order [Angry, Happy, Neutral, Sad]
3. Inference latency is acceptable for real-time webcam use
4. Flask API continues working end-to-end
