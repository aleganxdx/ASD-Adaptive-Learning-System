"""Experiment E (KDEF): Controlled subject-independent training & evaluation on KDEF.

Runs two controlled experiments on dataset/kdef_clean/ (48 train / 8 val / 14 test subjects):
  1. kdef_residual_cnn_ft: Fine-tune residual_cnn_l2_best.h5 (48x48x1) on KDEF train.
  2. kdef_mobilenetv2:     Two-stage MobileNetV2 (96x96x3 RGB) on high-res KDEF face crops.

Both use:
  - Subject-independent train (1,151), val (191), and held-out test (335) splits
  - Expression-preserving augmentation (rotation=10, shift=0.06, zoom=0.06, hflip=True)
  - No class weights needed (KDEF splits are already balanced: ~288/class)
  - Evaluation on KDEF held-out test (n=335) AND cross-check on FER2013 dev test (n=5,212)

Saves all outputs to model/experiment_e_kdef/ without touching production.
"""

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
from tensorflow.keras import callbacks, layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

SEED = 20261125
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

ROOT = Path(__file__).resolve().parents[1]
KDEF_DIR = ROOT / "dataset" / "kdef_clean"
FER2013_TEST_DIR = ROOT / "dataset" / "test"
RESIDUAL_L2_CKPT = ROOT / "model" / "experiment_residual_cnn_l2" / "residual_cnn_l2_best.h5"
MNV2_WEIGHTS = (
    ROOT / "model" / ".keras_cache"
    / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5"
)
EXP_DIR = ROOT / "model" / "experiment_e_kdef"
CLASSES = ["angry", "happy", "neutral", "sad"]


def load_split(split_dir: Path, img_size=(48, 48), color_mode="grayscale"):
    images, labels, paths = [], [], []
    for idx, cls in enumerate(CLASSES):
        cls_dir = split_dir / cls
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                img = cv2.resize(img, img_size)
                if color_mode == "grayscale":
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., np.newaxis]
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                images.append(img.astype("float32") / 255.0)
                labels.append(idx)
                paths.append(str(p))
    return np.array(images, dtype="float32"), np.array(labels, dtype="int32"), paths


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


def measure_latency_ms(model, shape_3d, n_runs=100):
    x = tf.constant(np.random.rand(1, *shape_3d).astype("float32"))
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


def eval_and_export(model, X_test, y_test, test_paths, X_val, y_val, X_fer, y_fer,
                    tag: str, hist_dict: dict, cfg: dict):
    val_pred = np.argmax(model.predict(X_val, batch_size=64, verbose=0), axis=1)
    val_acc = float(np.mean(val_pred == y_val))

    test_probs = model.predict(X_test, batch_size=64, verbose=0)
    test_pred = np.argmax(test_probs, axis=1)
    test_acc = float(np.mean(test_pred == y_test))
    cm = confusion_matrix(y_test, test_pred, labels=range(4))
    rep = classification_report(y_test, test_pred, target_names=CLASSES, digits=4, zero_division=0)
    prec, rec, f1, sup = precision_recall_fscore_support(y_test, test_pred, labels=range(4), zero_division=0)
    wf1 = float(np.average(f1, weights=sup))

    fer_pred = np.argmax(model.predict(X_fer, batch_size=128, verbose=0), axis=1)
    fer_acc = float(np.mean(fer_pred == y_fer))
    _, _, fer_f1, _ = precision_recall_fscore_support(y_fer, fer_pred, labels=range(4), zero_division=0)

    ckpt_path = EXP_DIR / f"{tag}_best.h5"
    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    latency = measure_latency_ms(model, tuple(X_test.shape[1:]))

    print(f"\n=== {tag} on KDEF Held-Out Test (n={len(y_test)}, 14 unseen subjects) ===")
    print(rep)
    print(f"KDEF Test Acc: {test_acc*100:.2f}% | Macro-F1: {np.mean(f1):.4f} | Weighted-F1: {wf1:.4f}")
    print(f"FER2013 Dev Test Cross-Eval: Acc={fer_acc*100:.2f}% | Macro-F1={np.mean(fer_f1):.4f}")
    print(f"Params: {model.count_params():,} | Size: {size_mb} MB | Latency: {latency}")
    print("Confusion Matrix:\n", cm)

    save_training_curves(hist_dict, EXP_DIR / f"{tag}_training_curves.png", tag)
    save_confusion_matrix(cm, CLASSES, test_acc, EXP_DIR / f"{tag}_kdef_confusion_matrix.png", f"{tag} — KDEF Test")

    results = {
        "architecture": tag,
        "dataset": "KDEF (subject-independent 48/8/14 split)",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "total_params": int(model.count_params()),
        "model_size_mb": size_mb,
        "latency": latency,
        "config": cfg,
        "kdef_validation": {"accuracy": round(val_acc, 4), "samples": int(len(y_val))},
        "kdef_heldout_test": {
            "accuracy": round(test_acc, 4),
            "samples": int(len(y_test)),
            "macro_precision": round(float(np.mean(prec)), 4),
            "macro_recall": round(float(np.mean(rec)), 4),
            "macro_f1": round(float(np.mean(f1)), 4),
            "weighted_f1": round(wf1, 4),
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
        "fer2013_cross_eval": {
            "accuracy": round(fer_acc, 4),
            "macro_f1": round(float(np.mean(fer_f1)), 4),
            "samples": int(len(y_fer)),
        },
    }
    with open(EXP_DIR / f"{tag}_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(EXP_DIR / f"{tag}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Model: {tag}\nDate: {results['timestamp']}\n")
        f.write(f"KDEF Held-Out Test Accuracy: {test_acc*100:.2f}% (n={len(y_test)})\n")
        f.write(f"FER2013 Cross-Eval Accuracy: {fer_acc*100:.2f}% (n={len(y_fer)})\n")
        f.write(f"Params: {model.count_params():,} | Size: {size_mb} MB | Latency: {latency}\n\n")
        f.write(rep)
        f.write(f"\nConfusion Matrix:\n{np.array2string(cm)}\n")
    with open(EXP_DIR / f"{tag}_kdef_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "true_label", "predicted_label", "correct", "confidence"])
        w.writeheader()
        for p, ti, pi, pr in zip(test_paths, y_test, test_pred, test_probs):
            w.writerow({
                "image_path": p,
                "true_label": CLASSES[int(ti)],
                "predicted_label": CLASSES[int(pi)],
                "correct": int(ti) == int(pi),
                "confidence": f"{float(pr[pi]):.6f}",
            })
    return results


def run_residual_kdef_finetune():
    print("\n--- E1: Fine-tuning residual_cnn_l2 on KDEF (48x48x1) ---")
    X_tr, y_tr, _ = load_split(KDEF_DIR / "train", (48, 48), "grayscale")
    X_va, y_va, _ = load_split(KDEF_DIR / "val", (48, 48), "grayscale")
    X_te, y_te, te_paths = load_split(KDEF_DIR / "test", (48, 48), "grayscale")
    X_fer, y_fer, _ = load_split(FER2013_TEST_DIR, (48, 48), "grayscale")

    y_tr_cat = to_categorical(y_tr, 4)
    y_va_cat = to_categorical(y_va, 4)

    aug = ImageDataGenerator(
        rotation_range=10, width_shift_range=0.06, height_shift_range=0.06,
        horizontal_flip=True, zoom_range=0.06,
    )
    flow = aug.flow(X_tr, y_tr_cat, batch_size=32, seed=SEED, shuffle=True)

    model = tf.keras.models.load_model(str(RESIDUAL_L2_CKPT))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    ckpt = EXP_DIR / "kdef_residual_cnn_ft_best.h5"
    cbs = [
        callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", mode="min", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=10, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ]
    h = model.fit(
        flow, steps_per_epoch=int(np.ceil(len(X_tr) / 32)), epochs=45,
        validation_data=(X_va, y_va_cat), callbacks=cbs, verbose=2,
    )
    h_dict = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    eval_and_export(
        model, X_te, y_te, te_paths, X_va, y_va, X_fer, y_fer,
        "kdef_residual_cnn_ft", h_dict,
        {"init": str(RESIDUAL_L2_CKPT), "lr": 2e-4, "batch_size": 32, "epochs_run": len(h_dict["loss"])},
    )


def run_mobilenetv2_kdef():
    print("\n--- E2: MobileNetV2 Transfer Learning on High-Res Color KDEF (96x96x3) ---")
    X_tr, y_tr, _ = load_split(KDEF_DIR / "train", (96, 96), "rgb")
    X_va, y_va, _ = load_split(KDEF_DIR / "val", (96, 96), "rgb")
    X_te, y_te, te_paths = load_split(KDEF_DIR / "test", (96, 96), "rgb")
    X_fer, y_fer, _ = load_split(FER2013_TEST_DIR, (96, 96), "rgb")

    y_tr_cat = to_categorical(y_tr, 4)
    y_va_cat = to_categorical(y_va, 4)

    aug = ImageDataGenerator(
        rotation_range=10, width_shift_range=0.06, height_shift_range=0.06,
        horizontal_flip=True, zoom_range=0.06,
    )
    flow = aug.flow(X_tr, y_tr_cat, batch_size=32, seed=SEED, shuffle=True)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(96, 96, 3), include_top=False, weights=None, alpha=1.0
    )
    base.load_weights(str(MNV2_WEIGHTS))
    base.trainable = False

    inp = layers.Input(shape=(96, 96, 3))
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inp)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    out = layers.Dense(4, activation="softmax")(x)
    model = models.Model(inp, out, name="kdef_mobilenetv2")

    # Stage 1: Frozen head
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    h1 = model.fit(
        flow, steps_per_epoch=int(np.ceil(len(X_tr) / 32)), epochs=15,
        validation_data=(X_va, y_va_cat),
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1)],
        verbose=2,
    )

    # Stage 2: Selective fine-tuning (BN frozen)
    base.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = (i >= 100) and (not isinstance(layer, layers.BatchNormalization))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    ckpt = EXP_DIR / "kdef_mobilenetv2_best.h5"
    cbs = [
        callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", mode="min", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=8, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]
    h2 = model.fit(
        flow, steps_per_epoch=int(np.ceil(len(X_tr) / 32)), epochs=35,
        validation_data=(X_va, y_va_cat), callbacks=cbs, verbose=2,
    )

    h_dict = {
        k: [float(v) for v in h1.history[k]] + [float(v) for v in h2.history[k]]
        for k in ("loss", "accuracy", "val_loss", "val_accuracy")
    }
    eval_and_export(
        model, X_te, y_te, te_paths, X_va, y_va, X_fer, y_fer,
        "kdef_mobilenetv2", h_dict,
        {"stage1_epochs": len(h1.history["loss"]), "stage2_epochs": len(h2.history["loss"]), "unfreeze_from": 100},
    )


def main():
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    run_residual_kdef_finetune()
    run_mobilenetv2_kdef()


if __name__ == "__main__":
    main()
