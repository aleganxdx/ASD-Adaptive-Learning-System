"""Experiment D: Improved Custom CNN with Squeeze-and-Excitation and Controlled Regularisation.

Supports controlled, single-variable experiments on top of residual_cnn_sad_boost:
  - --arch: residual_cnn | se_residual_cnn (SE attention before residual Add)
  - --se-ratio: Squeeze-and-Excitation reduction ratio (default: 8)
  - --l2: L2 weight regularisation factor on Conv2D/Dense (default: 0.0)
  - --dropout: Dense dropout rate (default: 0.35)
  - --label-smoothing: CategoricalCrossentropy label smoothing (default: 0.05)
  - --mixup-alpha: Beta(alpha, alpha) MixUp parameter; 0.0 disables MixUp (default: 0.0)
  - --weight-mode: sad_boost | balanced_v2 | balanced

Retains:
  - dataset/train_clean with stratified 80/20 split (SEED=20261125)
  - Expression-preserving augmentation (rotation=10, shift=0.06, zoom=0.06, hflip=True)
  - No brightness distortion, no shear distortion
  - Evaluation on unchanged dataset/test (5,212 development samples)

Saves all outputs to model/experiment_<name>/ without touching production.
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
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers, models, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

SEED = 20261125
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CLEAN_DIR = ROOT / "dataset" / "train_clean"
TEST_DIR = ROOT / "dataset" / "test"
CLASSES = ["angry", "happy", "neutral", "sad"]


def load_images_from_dir(base_dir: Path, img_size=(48, 48)):
    """Load grayscale images and integer labels in exact CLASSES order."""
    images, labels, paths = [], [], []
    for idx, cls in enumerate(CLASSES):
        cls_dir = base_dir / cls
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                if img.shape[:2] != img_size:
                    img = cv2.resize(img, img_size)
                images.append(img)
                labels.append(idx)
                paths.append(str(p))
    X = np.array(images, dtype="float32")[..., np.newaxis] / 255.0
    y = np.array(labels, dtype="int32")
    return X, y, paths


def _se_block(x, ratio=8, reg=None, name_prefix="se"):
    """Channel-wise Squeeze-and-Excitation attention block."""
    filters = int(x.shape[-1])
    se = layers.GlobalAveragePooling2D(name=f"{name_prefix}_gap")(x)
    se = layers.Reshape((1, 1, filters), name=f"{name_prefix}_reshape")(se)
    se = layers.Dense(
        max(filters // ratio, 4),
        activation="relu",
        kernel_regularizer=reg,
        name=f"{name_prefix}_squeeze",
    )(se)
    se = layers.Dense(
        filters,
        activation="sigmoid",
        kernel_regularizer=reg,
        name=f"{name_prefix}_excite",
    )(se)
    return layers.Multiply(name=f"{name_prefix}_scale")([x, se])


def build_cnn(
    use_se=True,
    se_ratio=8,
    l2_reg=0.0,
    dropout_dense=0.35,
    input_shape=(48, 48, 1),
    num_classes=4,
):
    """Build residual CNN (with optional SE attention blocks and L2 regularisation)."""
    reg = regularizers.l2(l2_reg) if l2_reg > 0 else None

    def _residual_block(x, filters, dropout_rate, block_idx):
        shortcut = x
        if int(x.shape[-1]) != filters:
            shortcut = layers.Conv2D(
                filters, 1, padding="same", use_bias=False, kernel_regularizer=reg
            )(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)

        y = layers.Conv2D(
            filters, 3, padding="same", use_bias=False, kernel_regularizer=reg
        )(x)
        y = layers.BatchNormalization()(y)
        y = layers.Activation("relu")(y)
        y = layers.Conv2D(
            filters, 3, padding="same", use_bias=False, kernel_regularizer=reg
        )(y)
        y = layers.BatchNormalization()(y)

        if use_se:
            # Place SE attention on the residual branch before the skip addition
            y = _se_block(y, ratio=se_ratio, reg=reg, name_prefix=f"se_b{block_idx}")

        y = layers.Add()([shortcut, y])
        y = layers.Activation("relu")(y)
        y = layers.SpatialDropout2D(dropout_rate)(y)
        return y

    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, kernel_regularizer=reg)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    for idx, (filters, drop) in enumerate(((32, 0.08), (64, 0.12), (128, 0.18)), start=1):
        x = _residual_block(x, filters, drop, block_idx=idx)
        x = layers.MaxPooling2D(2)(x)

    x = _residual_block(x, 192, 0.20, block_idx=4)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(dropout_dense)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    name = "se_residual_fer_cnn" if use_se else "residual_fer_cnn"
    return models.Model(inputs, outputs, name=name)


def mixup_generator(flow, alpha=0.2, seed=SEED):
    """Wrap an ImageDataGenerator flow with conservative MixUp."""
    rng = np.random.default_rng(seed)
    for x_b, y_b in flow:
        if alpha <= 0 or len(x_b) < 2:
            yield x_b, y_b
            continue
        lam = float(rng.beta(alpha, alpha))
        lam = max(lam, 1.0 - lam)  # keep primary sample dominant (>= 0.5)
        perm = rng.permutation(len(x_b))
        x_mix = lam * x_b + (1.0 - lam) * x_b[perm]
        y_mix = lam * y_b + (1.0 - lam) * y_b[perm]
        yield x_mix, y_mix


def save_training_curves(history, save_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history.history["loss"], label="Train Loss")
    ax1.plot(history.history["val_loss"], label="Val Loss")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history.history["accuracy"], label="Train Accuracy")
    ax2.plot(history.history["val_accuracy"], label="Val Accuracy")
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
    x = tf.constant(np.random.rand(1, 48, 48, 1).astype("float32"))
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Experiment name")
    parser.add_argument("--arch", choices=["residual_cnn", "se_residual_cnn"], default="se_residual_cnn")
    parser.add_argument("--se-ratio", type=int, default=8)
    parser.add_argument("--l2", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--val-split", type=float, default=0.20)
    parser.add_argument("--weight-mode", choices=["sad_boost", "balanced_v2", "balanced"], default="sad_boost")
    args = parser.parse_args()

    exp_dir = ROOT / "model" / f"experiment_{args.name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    model_path = exp_dir / f"{args.name}_best.h5"

    print(f"=== Experiment D: {args.name} ===")
    X_all, y_all, _ = load_images_from_dir(TRAIN_CLEAN_DIR)
    X_test, y_test, test_paths = load_images_from_dir(TEST_DIR)

    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all, test_size=args.val_split, stratify=y_all, random_state=SEED
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    if args.weight_mode == "sad_boost":
        class_weights = {0: 1.18, 1: 0.75, 2: 1.05, 3: 1.32}
    elif args.weight_mode == "balanced_v2":
        # Slightly higher Angry weight to recover Angry recall while preserving Sad boost
        class_weights = {0: 1.24, 1: 0.75, 2: 1.05, 3: 1.26}
    else:
        w = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
        class_weights = {int(c): float(wt) for c, wt in zip(np.unique(y_train), w)}
    print(f"Class weights ({args.weight_mode}): {class_weights}")

    y_train_cat = to_categorical(y_train, num_classes=4)
    y_val_cat = to_categorical(y_val, num_classes=4)

    train_datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.06,
        height_shift_range=0.06,
        horizontal_flip=True,
        zoom_range=0.06,
    )
    base_flow = train_datagen.flow(
        X_train, y_train_cat, batch_size=args.batch_size, seed=SEED, shuffle=True
    )
    train_input = mixup_generator(base_flow, alpha=args.mixup_alpha, seed=SEED) if args.mixup_alpha > 0 else base_flow

    model = build_cnn(
        use_se=(args.arch == "se_residual_cnn"),
        se_ratio=args.se_ratio,
        l2_reg=args.l2,
        dropout_dense=args.dropout,
    )
    total_params = int(model.count_params())
    print(f"Model: {model.name} | Total params: {total_params:,}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=["accuracy"],
    )

    cbs = [
        callbacks.ModelCheckpoint(str(model_path), monitor="val_loss", mode="min", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=10, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ]

    history = model.fit(
        train_input,
        steps_per_epoch=int(np.ceil(len(X_train) / args.batch_size)),
        epochs=args.epochs,
        validation_data=(X_val, y_val_cat),
        class_weight=class_weights,
        callbacks=cbs,
        verbose=2,
    )

    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    save_training_curves(history, exp_dir / f"{args.name}_training_curves.png", args.name)
    with open(exp_dir / f"{args.name}_history.json", "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    val_probs = model.predict(X_val, batch_size=128, verbose=0)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == y_val))

    test_probs = model.predict(X_test, batch_size=128, verbose=0)
    test_pred = np.argmax(test_probs, axis=1)
    test_acc = float(np.mean(test_pred == y_test))
    test_cm = confusion_matrix(y_test, test_pred, labels=range(4))
    test_report = classification_report(y_test, test_pred, target_names=CLASSES, digits=4, zero_division=0)
    prec, rec, f1, sup = precision_recall_fscore_support(y_test, test_pred, labels=range(4), zero_division=0)
    weighted_f1 = float(np.average(f1, weights=sup))

    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    latency = measure_latency_ms(model)

    print("\n--- Test Set Evaluation (development metrics) ---")
    print(test_report)
    print(f"Test Accuracy: {test_acc*100:.2f}% | Macro-F1: {np.mean(f1):.4f} | Weighted-F1: {weighted_f1:.4f}")
    print(f"Best Epoch: {best_epoch} | Size: {model_size_mb} MB | Latency: {latency}")
    print("Confusion Matrix:\n", test_cm)

    save_confusion_matrix(test_cm, CLASSES, test_acc, exp_dir / f"{args.name}_test_confusion_matrix.png", f"{args.name} — Test Set")

    results = {
        "architecture": args.name,
        "base_arch": args.arch,
        "total_params": total_params,
        "model_size_mb": model_size_mb,
        "latency": latency,
        "train_dir": str(TRAIN_CLEAN_DIR),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "config": {
            "epochs_run": len(history.history["loss"]),
            "best_epoch": best_epoch,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "val_split": args.val_split,
            "se_ratio": args.se_ratio if args.arch == "se_residual_cnn" else None,
            "l2_reg": args.l2,
            "dropout": args.dropout,
            "label_smoothing": args.label_smoothing,
            "mixup_alpha": args.mixup_alpha,
            "weight_mode": args.weight_mode,
            "class_weights": class_weights,
            "augmentation": "rotation=10, shift=0.06, zoom=0.06, hflip=True (no brightness/shear)",
        },
        "validation": {
            "accuracy": round(val_acc, 4),
            "best_val_loss": round(float(min(history.history["val_loss"])), 4),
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
    with open(exp_dir / f"{args.name}_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(exp_dir / f"{args.name}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Model: {args.name} ({total_params:,} params, {model_size_mb} MB)\n")
        f.write(f"Date: {results['timestamp']}\nTest Accuracy: {test_acc*100:.2f}%\n")
        f.write(f"Latency: {latency}\nTest Samples: {len(y_test)}\n\n{test_report}\n")
        f.write(f"Confusion Matrix:\n{np.array2string(test_cm)}\n")
    with open(exp_dir / f"{args.name}_test_predictions.csv", "w", newline="", encoding="utf-8") as f:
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


if __name__ == "__main__":
    main()
