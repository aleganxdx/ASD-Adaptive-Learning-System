"""Experiment C: Two-stage MobileNetV2 transfer learning for facial emotion recognition.

Stage 1: Frozen ImageNet MobileNetV2 backbone, train 4-class head.
Stage 2: Selective fine-tuning of top MobileNetV2 blocks (BatchNorm kept frozen).

Uses:
  - dataset/train_clean with stratified 80/20 split (SEED=20261125)
  - Expression-preserving augmentation (no brightness or shear distortion)
  - Sad-boost class weights: {0: 1.18, 1: 0.75, 2: 1.05, 3: 1.32}
  - Rescaling(2.0, offset=-1.0) inside the model so external input stays [0, 1] RGB,
    100% compatible with backend/emotion_engine.py.
  - Memory-efficient batch resizing (48x48x1 uint8 in RAM -> 96x96x3 float32 per batch).

Saves all outputs to model/experiment_mobilenetv2/ without touching production.
"""

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import Sequence, to_categorical

SEED = 20261125
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CLEAN_DIR = ROOT / "dataset" / "train_clean"
TEST_DIR = ROOT / "dataset" / "test"
WEIGHTS_PATH = (
    ROOT / "model" / ".keras_cache"
    / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5"
)
CLASSES = ["angry", "happy", "neutral", "sad"]
SAD_BOOST_WEIGHTS = {0: 1.18, 1: 0.75, 2: 1.05, 3: 1.32}


def load_grayscale_uint8(base_dir: Path, size=(48, 48)):
    """Load images as uint8 (N, 48, 48, 1) to keep RAM usage minimal (~46 MB)."""
    images, labels, paths = [], [], []
    for idx, cls in enumerate(CLASSES):
        cls_dir = base_dir / cls
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                if img.shape[:2] != size:
                    img = cv2.resize(img, size)
                images.append(img)
                labels.append(idx)
                paths.append(str(p))
    X = np.array(images, dtype="uint8")[..., np.newaxis]
    y = np.array(labels, dtype="int32")
    return X, y, paths


class Gray48ToRGB96Sequence(Sequence):
    """Memory-efficient batch generator: 48x48x1 uint8 -> 96x96x3 float32 [0, 1]."""

    def __init__(self, X, y_cat, batch_size=64, augment=False, seed=SEED):
        self.X = X
        self.y_cat = y_cat
        self.batch_size = batch_size
        self.augment = augment
        self.indices = np.arange(len(X))
        self.rng = np.random.default_rng(seed)
        if augment:
            self.aug = ImageDataGenerator(
                rotation_range=10,
                width_shift_range=0.06,
                height_shift_range=0.06,
                horizontal_flip=True,
                zoom_range=0.06,
            )
            self.rng.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def on_epoch_end(self):
        if self.augment:
            self.rng.shuffle(self.indices)

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        x_b = self.X[batch_idx].astype("float32") / 255.0
        if self.augment:
            x_aug = np.empty_like(x_b)
            for i in range(len(x_b)):
                x_aug[i] = self.aug.random_transform(x_b[i], seed=int(self.rng.integers(0, 1_000_000)))
            x_b = x_aug
        # Resize 48x48 -> 96x96 and convert grayscale -> RGB (3 channels)
        x_96 = tf.image.resize(x_b, (96, 96)).numpy()
        x_rgb = np.repeat(x_96, 3, axis=-1)
        return x_rgb, self.y_cat[batch_idx]


def build_mobilenetv2_model(num_classes=4, dropout_dense=0.35):
    """Build MobileNetV2 (alpha=1.0, 96x96x3) accepting [0, 1] RGB inputs."""
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Cached MobileNetV2 weights not found: {WEIGHTS_PATH}")

    base = tf.keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights=None,
        alpha=1.0,
    )
    base.load_weights(str(WEIGHTS_PATH))
    base.trainable = False  # Stage 1: frozen backbone

    inputs = layers.Input(shape=(96, 96, 3))
    # Map [0, 1] (from emotion_engine.py) -> [-1, 1] (expected by MobileNetV2)
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout_dense)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs, name="mobilenetv2_fer")
    return model, base


def save_training_curves(hist_dict, save_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(hist_dict["loss"], label="Train Loss")
    ax1.plot(hist_dict["val_loss"], label="Val Loss")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(hist_dict["accuracy"], label="Train Accuracy")
    ax2.plot(hist_dict["val_accuracy"], label="Val Accuracy")
    ax2.set_title(f"{title} — Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def save_confusion_matrix(cm, class_names, accuracy, save_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"{title}\nAccuracy: {accuracy*100:.1f}%", fontsize=11)
    thresh = cm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=13, fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def measure_latency_ms(model, n_runs=100):
    """Measure single-sample inference latency (matching emotion_engine.predict_fast)."""
    x = tf.constant(np.random.rand(1, 96, 96, 3).astype("float32"))
    # Warm-up
    for _ in range(5):
        _ = model(x, training=False)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model(x, training=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(times)), 2),
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
    }


def evaluate_and_save(model, test_seq, y_test, test_paths, val_seq, y_val,
                      exp_dir: Path, tag: str, history_dict: dict, config_dict: dict):
    val_probs = model.predict(val_seq, verbose=0)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == y_val))

    test_probs = model.predict(test_seq, verbose=0)
    test_pred = np.argmax(test_probs, axis=1)
    test_acc = float(np.mean(test_pred == y_test))
    test_cm = confusion_matrix(y_test, test_pred, labels=range(4))
    test_report = classification_report(y_test, test_pred, target_names=CLASSES, digits=4, zero_division=0)
    prec, rec, f1, sup = precision_recall_fscore_support(y_test, test_pred, labels=range(4), zero_division=0)
    weighted_f1 = float(np.average(f1, weights=sup))

    model_path = exp_dir / f"{tag}_best.h5"
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2) if model_path.is_file() else None
    latency = measure_latency_ms(model)

    print(f"\n--- {tag} Test Set Evaluation (development metrics) ---")
    print(test_report)
    print(f"Test Accuracy: {test_acc*100:.2f}% | Macro-F1: {np.mean(f1):.4f} | Weighted-F1: {weighted_f1:.4f}")
    print(f"Model Size: {model_size_mb} MB | Latency: {latency}")
    print("Confusion Matrix:\n", test_cm)

    save_confusion_matrix(test_cm, CLASSES, test_acc, exp_dir / f"{tag}_test_confusion_matrix.png", f"{tag} — Test Set")
    save_training_curves(history_dict, exp_dir / f"{tag}_training_curves.png", tag)

    results = {
        "architecture": tag,
        "train_dir": str(TRAIN_CLEAN_DIR),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "model_size_mb": model_size_mb,
        "latency": latency,
        "config": config_dict,
        "validation": {
            "accuracy": round(val_acc, 4),
            "best_val_loss": round(float(min(history_dict["val_loss"])), 4),
            "samples": int(len(y_val)),
        },
        "test_development": {
            "accuracy": round(test_acc, 4),
            "samples": int(len(y_test)),
            "macro_precision": round(float(np.mean(prec)), 4),
            "macro_recall": round(float(np.mean(rec)), 4),
            "macro_f1": round(float(np.mean(f1)), 4),
            "weighted_f1": round(weighted_f1, 4),
            "per_class": {
                cn: {
                    "precision": round(float(prec[i]), 4),
                    "recall": round(float(rec[i]), 4),
                    "f1": round(float(f1[i]), 4),
                    "support": int(sup[i]),
                }
                for i, cn in enumerate(CLASSES)
            },
        },
    }
    with open(exp_dir / f"{tag}_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(exp_dir / f"{tag}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Model: {tag}\nDate: {results['timestamp']}\nTest Accuracy: {test_acc*100:.2f}%\n")
        f.write(f"Model Size: {model_size_mb} MB | Latency: {latency}\n")
        f.write(f"Test Samples: {len(y_test)}\n\n{test_report}\nConfusion Matrix:\n{np.array2string(test_cm)}\n")
    with open(exp_dir / f"{tag}_test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "true_label", "predicted_label", "correct", "confidence"])
        writer.writeheader()
        for p, t_idx, p_idx, probs_row in zip(test_paths, y_test, test_pred, test_probs):
            writer.writerow({
                "image_path": p,
                "true_label": CLASSES[int(t_idx)],
                "predicted_label": CLASSES[int(p_idx)],
                "correct": int(t_idx) == int(p_idx),
                "confidence": f"{float(probs_row[p_idx]):.6f}",
            })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-epochs", type=int, default=12)
    parser.add_argument("--stage2-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--unfreeze-from", type=int, default=100, help="Layer index in MobileNetV2 to unfreeze from")
    args = parser.parse_args()

    exp_dir = ROOT / "model" / "experiment_mobilenetv2"
    exp_dir.mkdir(parents=True, exist_ok=True)

    print("=== Experiment C: MobileNetV2 Transfer Learning ===")
    X_all, y_all, _ = load_grayscale_uint8(TRAIN_CLEAN_DIR)
    X_test, y_test, test_paths = load_grayscale_uint8(TEST_DIR)

    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=SEED
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"Class weights (sad_boost): {SAD_BOOST_WEIGHTS}")

    y_train_cat = to_categorical(y_train, num_classes=4)
    y_val_cat = to_categorical(y_val, num_classes=4)
    y_test_cat = to_categorical(y_test, num_classes=4)

    train_seq = Gray48ToRGB96Sequence(X_train, y_train_cat, batch_size=args.batch_size, augment=True, seed=SEED)
    val_seq = Gray48ToRGB96Sequence(X_val, y_val_cat, batch_size=args.batch_size, augment=False)
    test_seq = Gray48ToRGB96Sequence(X_test, y_test_cat, batch_size=args.batch_size, augment=False)

    model, base = build_mobilenetv2_model(num_classes=4, dropout_dense=0.35)
    print(f"Total params: {model.count_params():,}")

    # ── Stage 1: Frozen Backbone ──────────────────────────────────────────────
    print("\n--- Stage 1: Training Classification Head (Backbone Frozen) ---")
    s1_ckpt = exp_dir / "mobilenetv2_stage1_best.h5"
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    s1_cbs = [
        callbacks.ModelCheckpoint(str(s1_ckpt), monitor="val_loss", mode="min", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=4, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
    ]
    h1 = model.fit(
        train_seq,
        epochs=args.stage1_epochs,
        validation_data=val_seq,
        class_weight=SAD_BOOST_WEIGHTS,
        callbacks=s1_cbs,
        verbose=2,
    )
    h1_dict = {k: [float(v) for v in vals] for k, vals in h1.history.items()}
    evaluate_and_save(
        model, test_seq, y_test, test_paths, val_seq, y_val,
        exp_dir, "mobilenetv2_stage1", h1_dict,
        {
            "stage": "1_frozen_backbone",
            "epochs_run": len(h1_dict["loss"]),
            "best_epoch": int(np.argmin(h1_dict["val_loss"]) + 1),
            "batch_size": args.batch_size,
            "learning_rate": 1e-3,
            "class_weights": SAD_BOOST_WEIGHTS,
            "augmentation": "rotation=10, shift=0.06, zoom=0.06, hflip=True (no brightness/shear)",
        },
    )

    # ── Stage 2: Selective Backbone Fine-Tuning ───────────────────────────────
    print(f"\n--- Stage 2: Selective Fine-Tuning (unfreezing from layer {args.unfreeze_from}, keeping BN frozen) ---")
    base.trainable = True
    for i, layer in enumerate(base.layers):
        if i < args.unfreeze_from or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    trainable_params = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    print(f"Stage 2 trainable params: {trainable_params:,}")

    s2_ckpt = exp_dir / "mobilenetv2_stage2_best.h5"
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    s2_cbs = [
        callbacks.ModelCheckpoint(str(s2_ckpt), monitor="val_loss", mode="min", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=7, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]
    h2 = model.fit(
        train_seq,
        epochs=args.stage2_epochs,
        validation_data=val_seq,
        class_weight=SAD_BOOST_WEIGHTS,
        callbacks=s2_cbs,
        verbose=2,
    )
    h2_dict = {k: [float(v) for v in vals] for k, vals in h2.history.items()}
    evaluate_and_save(
        model, test_seq, y_test, test_paths, val_seq, y_val,
        exp_dir, "mobilenetv2_stage2", h2_dict,
        {
            "stage": f"2_finetune_from_{args.unfreeze_from}",
            "epochs_run": len(h2_dict["loss"]),
            "best_epoch": int(np.argmin(h2_dict["val_loss"]) + 1),
            "batch_size": args.batch_size,
            "learning_rate": 1e-4,
            "class_weights": SAD_BOOST_WEIGHTS,
            "augmentation": "rotation=10, shift=0.06, zoom=0.06, hflip=True (no brightness/shear)",
        },
    )


if __name__ == "__main__":
    main()
