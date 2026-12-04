"""Improved training pipeline for the four-class facial emotion model.

Supports multiple architectures and training configurations:
  - residual_cnn:   The existing custom residual CNN (baseline).
  - mobilenetv2:    MobileNetV2 with fine-tuning.
  - efficientnetb0: EfficientNetB0 with fine-tuning.

Features:
  - Stratified train/validation split from dataset/train_clean.
  - Class-weighted loss to address imbalance.
  - Data augmentation (conservative, expression-preserving).
  - Early stopping, LR scheduling, best-checkpoint saving.
  - Detailed training history and metrics export.
  - Fixed random seeds for reproducibility.
  - Saves training curves (loss + accuracy).
  - Does NOT touch the test set during training.

Usage:
    python training/train_improved.py --arch residual_cnn
    python training/train_improved.py --arch mobilenetv2
    python training/train_improved.py --arch efficientnetb0
    python training/train_improved.py --arch residual_cnn --train-dir dataset/train_clean

All candidates save to model/experiment_<arch>/ to avoid overwriting production.
"""

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Fix random seeds for reproducibility
SEED = 20261125
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DIR = ROOT / "dataset" / "train_clean"
TEST_DIR = ROOT / "dataset" / "test"
REPORT_DIR = ROOT / "eval_reports"
EXPECTED_CLASSES = ["angry", "happy", "neutral", "sad"]


def build_residual_cnn(input_shape=(48, 48, 1), num_classes=4, dropout_dense=0.35):
    """The existing custom residual CNN architecture (baseline)."""

    def _residual_block(x, filters, dropout_rate):
        shortcut = x
        if int(x.shape[-1]) != filters:
            shortcut = layers.Conv2D(filters, 1, padding="same", use_bias=False)(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)
        y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        y = layers.BatchNormalization()(y)
        y = layers.Activation("relu")(y)
        y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
        y = layers.BatchNormalization()(y)
        y = layers.Add()([shortcut, y])
        y = layers.Activation("relu")(y)
        y = layers.SpatialDropout2D(dropout_rate)(y)
        return y

    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    for filters, dropout in ((32, 0.08), (64, 0.12), (128, 0.18)):
        x = _residual_block(x, filters, dropout)
        x = layers.MaxPooling2D(2)(x)
    x = _residual_block(x, 192, 0.20)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout_dense)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="residual_fer_cnn")


def build_mobilenetv2(input_shape=(96, 96, 3), num_classes=4, dropout_dense=0.4):
    """MobileNetV2 with transfer learning from ImageNet."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        alpha=0.5,  # Smaller variant for efficiency
    )
    # Freeze early layers, fine-tune later ones
    for layer in base.layers[:100]:
        layer.trainable = False
    for layer in base.layers[100:]:
        layer.trainable = True

    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout_dense)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="mobilenetv2_fer")


def build_efficientnetb0(input_shape=(96, 96, 3), num_classes=4, dropout_dense=0.4):
    """EfficientNetB0 with transfer learning from ImageNet."""
    base = tf.keras.applications.EfficientNetB0(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    # Freeze first 200 layers
    for layer in base.layers[:200]:
        layer.trainable = False
    for layer in base.layers[200:]:
        layer.trainable = True

    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout_dense)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="efficientnetb0_fer")


ARCHITECTURES = {
    "residual_cnn": {
        "build_fn": build_residual_cnn,
        "img_size": (48, 48),
        "color_mode": "grayscale",
        "channels": 1,
    },
    "mobilenetv2": {
        "build_fn": build_mobilenetv2,
        "img_size": (96, 96),
        "color_mode": "rgb",
        "channels": 3,
    },
    "efficientnetb0": {
        "build_fn": build_efficientnetb0,
        "img_size": (96, 96),
        "color_mode": "rgb",
        "channels": 3,
    },
}


def save_training_curves(history, save_dir: Path, arch_name: str):
    """Save training/validation loss and accuracy curves."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Loss
        ax1.plot(history.history["loss"], label="Train Loss")
        ax1.plot(history.history["val_loss"], label="Val Loss")
        ax1.set_title(f"{arch_name} — Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Accuracy
        ax2.plot(history.history["accuracy"], label="Train Accuracy")
        ax2.plot(history.history["val_accuracy"], label="Val Accuracy")
        ax2.set_title(f"{arch_name} — Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(str(save_dir / f"{arch_name}_training_curves.png"), dpi=150)
        plt.close(fig)
        print(f"  Training curves saved: {save_dir / f'{arch_name}_training_curves.png'}")
    except ImportError:
        print("  [WARN] matplotlib not available; skipping training curves.")


def save_confusion_matrix(cm, class_names, accuracy, save_path: Path, title: str):
    """Save confusion matrix as an image."""
    try:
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
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(str(save_path), dpi=150)
        plt.close(fig)
    except ImportError:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()),
                        default="residual_cnn",
                        help="Model architecture to train.")
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR,
                        help="Training data directory.")
    parser.add_argument("--epochs", type=int, default=60,
                        help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Training batch size.")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Initial learning rate.")
    parser.add_argument("--val-split", type=float, default=0.15,
                        help="Validation split ratio (from training data).")
    parser.add_argument("--dropout", type=float, default=None,
                        help="Dense dropout rate (default: arch-specific).")
    parser.add_argument("--label-smoothing", type=float, default=0.05,
                        help="Label smoothing factor.")
    parser.add_argument("--patience", type=int, default=12,
                        help="Early stopping patience.")
    parser.add_argument("--no-class-weights", action="store_true",
                        help="Disable class-weighted loss.")
    parser.add_argument("--no-augmentation", action="store_true",
                        help="Disable data augmentation.")
    args = parser.parse_args()

    arch_config = ARCHITECTURES[args.arch]
    img_size = arch_config["img_size"]
    color_mode = arch_config["color_mode"]
    channels = arch_config["channels"]

    train_dir = args.train_dir.resolve()
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    # Output directories
    experiment_dir = ROOT / "model" / f"experiment_{args.arch}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    report_dir = REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)

    model_save_path = experiment_dir / f"{args.arch}_best.h5"

    print("=" * 60)
    print(f"  Training: {args.arch}")
    print(f"  Input:    {img_size[0]}x{img_size[1]}x{channels} ({color_mode})")
    print(f"  Data:     {train_dir}")
    print(f"  Epochs:   {args.epochs}  Batch: {args.batch_size}  LR: {args.lr}")
    print(f"  Val split: {args.val_split}  Patience: {args.patience}")
    print(f"  Seed:     {SEED}")
    print("=" * 60)

    # Data generators
    if args.no_augmentation:
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            validation_split=args.val_split,
        )
    else:
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            rotation_range=12,
            width_shift_range=0.08,
            height_shift_range=0.08,
            horizontal_flip=True,
            zoom_range=0.08,
            brightness_range=(0.85, 1.15),
            shear_range=3,
            validation_split=args.val_split,
        )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=args.val_split,
    )

    train_gen = train_datagen.flow_from_directory(
        str(train_dir), target_size=img_size, color_mode=color_mode,
        batch_size=args.batch_size, class_mode="categorical", shuffle=True,
        subset="training", seed=SEED,
    )
    val_gen = val_datagen.flow_from_directory(
        str(train_dir), target_size=img_size, color_mode=color_mode,
        batch_size=args.batch_size, class_mode="categorical", shuffle=False,
        subset="validation", seed=SEED,
    )

    actual_classes = list(train_gen.class_indices)
    if actual_classes != EXPECTED_CLASSES:
        raise ValueError(
            f"Expected class folders {EXPECTED_CLASSES}, found {actual_classes}")

    print(f"\nClass mapping: {train_gen.class_indices}")
    print(f"Training samples:   {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")

    # Class weights
    class_weights = None
    if not args.no_class_weights:
        labels = train_gen.classes
        weights = compute_class_weight(
            class_weight="balanced", classes=np.unique(labels), y=labels)
        class_weights = {int(label): float(weight)
                         for label, weight in zip(np.unique(labels), weights)}
        print(f"Class weights: {class_weights}")
    else:
        print("Class weights: disabled")

    # Build model
    dropout_val = args.dropout if args.dropout is not None else (
        0.35 if args.arch == "residual_cnn" else 0.4)

    input_shape = (img_size[0], img_size[1], channels)
    model = arch_config["build_fn"](
        input_shape=input_shape,
        num_classes=len(EXPECTED_CLASSES),
        dropout_dense=dropout_val,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=args.label_smoothing),
        metrics=["accuracy"],
    )

    print(f"\nModel: {model.name}")
    print(f"Total params: {model.count_params():,}")
    trainable = sum(
        tf.keras.backend.count_params(w)
        for w in model.trainable_weights
    )
    print(f"Trainable params: {trainable:,}")

    # Callbacks
    training_callbacks = [
        callbacks.ModelCheckpoint(
            str(model_save_path), monitor="val_loss", mode="min",
            save_best_only=True, verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=args.patience,
            restore_best_weights=True, verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5,
            min_lr=1e-6, verbose=1,
        ),
    ]

    # Train
    print(f"\nTraining started at {datetime.now().strftime('%H:%M:%S')}...")
    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=training_callbacks,
    )
    print(f"Training ended at {datetime.now().strftime('%H:%M:%S')}")

    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    best_val_loss = float(min(history.history["val_loss"]))
    best_val_acc = float(history.history["val_accuracy"][best_epoch - 1])

    # Save training curves
    save_training_curves(history, experiment_dir, args.arch)

    # Save training history
    history_path = experiment_dir / f"{args.arch}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vals]
                   for k, vals in history.history.items()}, f, indent=2)

    # Evaluate on validation set
    print("\n--- Validation Set Evaluation ---")
    val_gen.reset()
    val_probs = model.predict(val_gen, verbose=1)
    val_true = val_gen.classes
    val_pred = np.argmax(val_probs, axis=1)
    class_names = list(val_gen.class_indices)

    val_report = classification_report(
        val_true, val_pred, target_names=class_names, digits=4, zero_division=0)
    val_cm = confusion_matrix(val_true, val_pred, labels=range(len(class_names)))
    val_acc = np.mean(val_true == val_pred)

    print(val_report)
    print(f"Validation Accuracy: {val_acc*100:.2f}%")

    # Save validation confusion matrix
    save_confusion_matrix(
        val_cm, class_names, val_acc,
        experiment_dir / f"{args.arch}_val_confusion_matrix.png",
        f"{args.arch} — Validation Set",
    )

    # Evaluate on test set (reserved — development metrics only)
    print("\n--- Test Set Evaluation (development metrics — NOT independent) ---")
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_gen = test_datagen.flow_from_directory(
        str(TEST_DIR), target_size=img_size, color_mode=color_mode,
        batch_size=args.batch_size, class_mode="categorical", shuffle=False,
    )

    if list(test_gen.class_indices) != EXPECTED_CLASSES:
        print("[ERROR] Test class order mismatch!")
    else:
        test_probs = model.predict(test_gen, verbose=1)
        test_true = test_gen.classes
        test_pred = np.argmax(test_probs, axis=1)

        test_report = classification_report(
            test_true, test_pred, target_names=class_names, digits=4,
            zero_division=0)
        test_cm = confusion_matrix(test_true, test_pred,
                                   labels=range(len(class_names)))
        test_acc = np.mean(test_true == test_pred)

        print(test_report)
        print(f"Test Accuracy: {test_acc*100:.2f}%")

        save_confusion_matrix(
            test_cm, class_names, test_acc,
            experiment_dir / f"{args.arch}_test_confusion_matrix.png",
            f"{args.arch} — Test Set (development)",
        )

        # Save per-class metrics for comparison
        from sklearn.metrics import precision_recall_fscore_support
        prec, rec, f1, sup = precision_recall_fscore_support(
            test_true, test_pred, labels=range(len(class_names)),
            zero_division=0)

        # Save detailed results
        results = {
            "architecture": args.arch,
            "train_dir": str(train_dir),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "seed": SEED,
            "config": {
                "epochs_run": len(history.history["loss"]),
                "best_epoch": best_epoch,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "dropout": dropout_val,
                "label_smoothing": args.label_smoothing,
                "class_weights": class_weights,
                "augmentation": not args.no_augmentation,
                "val_split": args.val_split,
            },
            "validation": {
                "accuracy": round(float(val_acc), 4),
                "best_val_loss": round(best_val_loss, 4),
                "samples": int(len(val_true)),
            },
            "test_development": {
                "accuracy": round(float(test_acc), 4),
                "samples": int(len(test_true)),
                "macro_precision": round(float(np.mean(prec)), 4),
                "macro_recall": round(float(np.mean(rec)), 4),
                "macro_f1": round(float(np.mean(f1)), 4),
                "per_class": {
                    cn: {
                        "precision": round(float(prec[i]), 4),
                        "recall": round(float(rec[i]), 4),
                        "f1": round(float(f1[i]), 4),
                        "support": int(sup[i]),
                    }
                    for i, cn in enumerate(class_names)
                },
            },
            "note": "Test set has been used in previous iterations. "
                    "Results are development metrics, not independent test results.",
        }

        results_path = experiment_dir / f"{args.arch}_results.json"
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved: {results_path}")

        # Save test classification report
        report_path = experiment_dir / f"{args.arch}_classification_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"Model: {args.arch}\n")
            f.write(f"Date: {results['timestamp']}\n")
            f.write(f"Test Accuracy: {test_acc*100:.2f}%\n")
            f.write(f"Test Samples: {len(test_true)}\n")
            f.write(f"NOTE: Development metrics (test set previously used)\n\n")
            f.write(test_report)
            f.write(f"\nConfusion Matrix:\n{np.array2string(test_cm)}\n")

        # Save per-sample predictions
        pred_csv = experiment_dir / f"{args.arch}_test_predictions.csv"
        with open(pred_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "image_path", "true_label", "predicted_label",
                "correct", "confidence"])
            writer.writeheader()
            for path, true_idx, pred_idx, probs_row in zip(
                test_gen.filepaths, test_true, test_pred, test_probs):
                writer.writerow({
                    "image_path": path,
                    "true_label": class_names[int(true_idx)],
                    "predicted_label": class_names[int(pred_idx)],
                    "correct": int(true_idx) == int(pred_idx),
                    "confidence": f"{float(probs_row[pred_idx]):.6f}",
                })

    print(f"\nModel saved: {model_save_path}")
    print(f"Best epoch: {best_epoch} (val_loss={best_val_loss:.4f})")
    print(f"Use this model with: EMOTION_MODEL_PATH={model_save_path}")


if __name__ == "__main__":
    main()
