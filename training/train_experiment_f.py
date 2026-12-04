"""Experiment F: Joint-Dataset Facial Emotion Recognition Training (FER2013 + KDEF).

Trains three controlled models initialized independently from Experiment D2
(model/experiment_residual_cnn_l2/residual_cnn_l2_best.h5):
  - F1: joint_fer_kdef_natural  (93.4% FER2013 / 6.6% KDEF)
  - F2: joint_fer_kdef_75_25    (75.0% FER2013 / 25.0% KDEF)
  - F3: joint_fer_kdef_50_50    (50.0% FER2013 / 50.0% KDEF)

All experiments share:
  - Identical architecture (residual_fer_cnn, 913,188 params, L2=1e-4)
  - Identical optimizer updates per epoch (273 batches of 64)
  - Identical max epochs (55), LR schedule (factor=0.5, patience=4), EarlyStopping (patience=10)
  - Identical expression-preserving augmentation and D2 class weights
  - Multi-dataset validation using joint_validation_score = 0.5 * (fer_val_f1 + kdef_val_f1)
  - Separate evaluation on FER2013 test (5,212) and KDEF test (335, 14 unseen subjects)

Saves everything under model/experiment_f/ without touching production.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import Counter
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
from tensorflow.keras import callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import Sequence, to_categorical

SEED = 20261125
ROOT = Path(__file__).resolve().parents[1]
FER_TRAIN_CLEAN = ROOT / "dataset" / "train_clean"
FER_TEST_DIR = ROOT / "dataset" / "test"
KDEF_DIR = ROOT / "dataset" / "kdef_clean"
D2_CKPT = ROOT / "model" / "experiment_residual_cnn_l2" / "residual_cnn_l2_best.h5"
EXP_F_DIR = ROOT / "model" / "experiment_f"

CLASSES = ["angry", "happy", "neutral", "sad"]
D2_CLASS_WEIGHTS = {0: 1.18, 1: 0.75, 2: 1.05, 3: 1.32}
BATCH_SIZE = 64
MAX_EPOCHS = 55
INITIAL_LR = 5e-4


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_fer_split():
    """Load FER2013 train_clean with exact D2 80/20 stratified split and FER2013 test."""
    paths, labels = [], []
    for idx, cls in enumerate(CLASSES):
        for p in sorted((FER_TRAIN_CLEAN / cls).iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(p)
                labels.append(idx)

    tr_paths, va_paths, tr_y, va_y = train_test_split(
        paths, labels, test_size=0.20, stratify=labels, random_state=SEED
    )

    def _read_all(p_list):
        arr = []
        for p in p_list:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img.shape[:2] != (48, 48):
                img = cv2.resize(img, (48, 48))
            arr.append(img)
        return np.array(arr, dtype="float32")[..., np.newaxis] / 255.0

    X_tr = _read_all(tr_paths)
    X_va = _read_all(va_paths)
    y_tr = np.array(tr_y, dtype="int32")
    y_va = np.array(va_y, dtype="int32")

    te_paths, te_y = [], []
    for idx, cls in enumerate(CLASSES):
        for p in sorted((FER_TEST_DIR / cls).iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                te_paths.append(p)
                te_y.append(idx)
    X_te = _read_all(te_paths)
    y_te = np.array(te_y, dtype="int32")

    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te, [str(p) for p in te_paths])


def load_kdef_split():
    """Load KDEF train, val, and held-out test splits as 48x48x1 [0, 1] float32."""
    out = {}
    for sp in ("train", "val", "test"):
        arr, labels, paths = [], [], []
        for idx, cls in enumerate(CLASSES):
            for p in sorted((KDEF_DIR / sp / cls).iterdir()):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if img.shape[:2] != (48, 48):
                        img = cv2.resize(img, (48, 48))
                    arr.append(img)
                    labels.append(idx)
                    paths.append(str(p))
        X = np.array(arr, dtype="float32")[..., np.newaxis] / 255.0
        y = np.array(labels, dtype="int32")
        out[sp] = (X, y, paths)
    return out["train"], out["val"], out["test"]


class JointDatasetSequence(Sequence):
    """Dataset-aware batch sampler with fixed steps_per_epoch and dynamic augmentation."""

    def __init__(
        self,
        X_fer,
        y_fer,
        X_kdef,
        y_kdef,
        mode="natural",
        batch_size=BATCH_SIZE,
        steps_per_epoch=273,
        seed=SEED,
    ):
        self.X_fer = X_fer
        self.y_fer_cat = to_categorical(y_fer, 4)
        self.y_fer = y_fer
        self.X_kdef = X_kdef
        self.y_kdef_cat = to_categorical(y_kdef, 4)
        self.y_kdef = y_kdef
        self.mode = mode
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.rng = np.random.default_rng(seed)
        self.aug = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.06,
            height_shift_range=0.06,
            horizontal_flip=True,
            zoom_range=0.06,
        )

        # Stats tracking across epochs
        self.total_fer_exposures = 0
        self.total_kdef_exposures = 0
        self.effective_class_counts = Counter()

        self._build_epoch_plan()

    def _build_epoch_plan(self):
        self.batches = []
        if self.mode == "natural":
            # Combine all indices and shuffle
            n_fer = len(self.X_fer)
            n_kdef = len(self.X_kdef)
            all_items = [(0, i) for i in range(n_fer)] + [(1, i) for i in range(n_kdef)]
            order = self.rng.permutation(len(all_items))
            for s in range(self.steps_per_epoch):
                start = s * self.batch_size
                end = min(start + self.batch_size, len(order))
                chosen = [all_items[idx] for idx in order[start:end]]
                self.batches.append(chosen)
        else:
            kdef_per_batch = 16 if self.mode == "75_25" else 32
            fer_per_batch = self.batch_size - kdef_per_batch

            fer_pool = self.rng.permutation(len(self.X_fer)).tolist()
            kdef_pool = self.rng.permutation(len(self.X_kdef)).tolist()
            fer_ptr, kdef_ptr = 0, 0

            for _ in range(self.steps_per_epoch):
                chosen = []
                for _ in range(fer_per_batch):
                    if fer_ptr >= len(fer_pool):
                        fer_pool = self.rng.permutation(len(self.X_fer)).tolist()
                        fer_ptr = 0
                    chosen.append((0, fer_pool[fer_ptr]))
                    fer_ptr += 1
                for _ in range(kdef_per_batch):
                    if kdef_ptr >= len(kdef_pool):
                        kdef_pool = self.rng.permutation(len(self.X_kdef)).tolist()
                        kdef_ptr = 0
                    chosen.append((1, kdef_pool[kdef_ptr]))
                    kdef_ptr += 1
                self.rng.shuffle(chosen)
                self.batches.append(chosen)

    def __len__(self):
        return self.steps_per_epoch

    def on_epoch_end(self):
        self._build_epoch_plan()

    def __getitem__(self, idx):
        chosen = self.batches[idx]
        bs = len(chosen)
        xb = np.empty((bs, 48, 48, 1), dtype="float32")
        yb = np.empty((bs, 4), dtype="float32")
        sw = np.empty((bs,), dtype="float32")

        for i, (src, s_idx) in enumerate(chosen):
            if src == 0:
                img = self.X_fer[s_idx]
                lbl_cat = self.y_fer_cat[s_idx]
                lbl = int(self.y_fer[s_idx])
                self.total_fer_exposures += 1
            else:
                img = self.X_kdef[s_idx]
                lbl_cat = self.y_kdef_cat[s_idx]
                lbl = int(self.y_kdef[s_idx])
                self.total_kdef_exposures += 1

            self.effective_class_counts[CLASSES[lbl]] += 1
            xb[i] = self.aug.random_transform(
                img, seed=int(self.rng.integers(0, 1_000_000))
            )
            yb[i] = lbl_cat
            sw[i] = D2_CLASS_WEIGHTS[lbl]

        return xb, yb, sw


class MultiDatasetValidationCallback(callbacks.Callback):
    """Evaluate FER2013 val and KDEF val separately; select checkpoint by joint score."""

    def __init__(
        self,
        X_fer_val,
        y_fer_val,
        X_kdef_val,
        y_kdef_val,
        exp_dir: Path,
        patience_es=10,
        patience_lr=4,
        lr_factor=0.5,
        min_lr=1e-6,
    ):
        super().__init__()
        self.X_fer_val = X_fer_val
        self.y_fer_val = y_fer_val
        self.y_fer_cat = to_categorical(y_fer_val, 4)
        self.X_kdef_val = X_kdef_val
        self.y_kdef_val = y_kdef_val
        self.y_kdef_cat = to_categorical(y_kdef_val, 4)
        self.exp_dir = exp_dir
        self.best_ckpt = exp_dir / "best_model.h5"
        self.latest_ckpt = exp_dir / "latest_model.h5"

        self.patience_es = patience_es
        self.patience_lr = patience_lr
        self.lr_factor = lr_factor
        self.min_lr = min_lr

        self.best_score = -1.0
        self.best_epoch = 0
        self.best_weights = None
        self.wait_es = 0
        self.wait_lr = 0

        self.history_log = {
            "train_loss": [],
            "train_accuracy": [],
            "fer_val_loss": [],
            "fer_val_accuracy": [],
            "fer_val_macro_f1": [],
            "kdef_val_loss": [],
            "kdef_val_accuracy": [],
            "kdef_val_macro_f1": [],
            "joint_validation_score": [],
            "harmonic_mean_f1": [],
            "worst_domain_f1": [],
            "lr": [],
        }

    def _eval_domain(self, X, y, y_cat):
        probs = self.model.predict(X, batch_size=128, verbose=0)
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y))
        _, _, f1, _ = precision_recall_fscore_support(
            y, preds, labels=range(4), zero_division=0
        )
        macro_f1 = float(np.mean(f1))
        cce = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
        loss = float(cce(y_cat, probs).numpy())
        return loss, acc, macro_f1

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        ep = epoch + 1
        fer_loss, fer_acc, fer_f1 = self._eval_domain(
            self.X_fer_val, self.y_fer_val, self.y_fer_cat
        )
        kdef_loss, kdef_acc, kdef_f1 = self._eval_domain(
            self.X_kdef_val, self.y_kdef_val, self.y_kdef_cat
        )

        joint_score = 0.5 * fer_f1 + 0.5 * kdef_f1
        hmean_f1 = (2.0 * fer_f1 * kdef_f1) / max(fer_f1 + kdef_f1, 1e-12)
        worst_f1 = min(fer_f1, kdef_f1)
        cur_lr = float(tf.keras.backend.get_value(self.model.optimizer.lr))

        self.history_log["train_loss"].append(float(logs.get("loss", 0.0)))
        self.history_log["train_accuracy"].append(float(logs.get("accuracy", 0.0)))
        self.history_log["fer_val_loss"].append(fer_loss)
        self.history_log["fer_val_accuracy"].append(fer_acc)
        self.history_log["fer_val_macro_f1"].append(fer_f1)
        self.history_log["kdef_val_loss"].append(kdef_loss)
        self.history_log["kdef_val_accuracy"].append(kdef_acc)
        self.history_log["kdef_val_macro_f1"].append(kdef_f1)
        self.history_log["joint_validation_score"].append(joint_score)
        self.history_log["harmonic_mean_f1"].append(hmean_f1)
        self.history_log["worst_domain_f1"].append(worst_f1)
        self.history_log["lr"].append(cur_lr)

        print(
            f"Epoch {ep:02d} | train_acc={logs.get('accuracy', 0):.4f} | "
            f"FER val_acc={fer_acc:.4f} val_F1={fer_f1:.4f} | "
            f"KDEF val_acc={kdef_acc:.4f} val_F1={kdef_f1:.4f} | "
            f"joint={joint_score:.4f} (best={self.best_score:.4f}) | lr={cur_lr:.2e}"
        )

        if joint_score > self.best_score + 1e-5:
            self.best_score = joint_score
            self.best_epoch = ep
            self.best_weights = self.model.get_weights()
            self.model.save(str(self.best_ckpt))
            self.wait_es = 0
            self.wait_lr = 0
            print(f"  -> New best joint_validation_score={joint_score:.4f}, saved {self.best_ckpt.name}")
        else:
            self.wait_es += 1
            self.wait_lr += 1
            if self.wait_lr >= self.patience_lr and cur_lr > self.min_lr:
                new_lr = max(cur_lr * self.lr_factor, self.min_lr)
                tf.keras.backend.set_value(self.model.optimizer.lr, new_lr)
                self.wait_lr = 0
                print(f"  -> ReduceLROnPlateau: lr -> {new_lr:.2e}")
            if self.wait_es >= self.patience_es:
                print(f"  -> EarlyStopping triggered at epoch {ep}; restoring epoch {self.best_epoch} weights.")
                self.model.stop_training = True

        # Save recoverable latest state every epoch
        self.model.save(str(self.latest_ckpt))
        with open(self.exp_dir / "training_history.json", "w", encoding="utf-8") as f:
            json.dump(self.history_log, f, indent=2)

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def save_joint_curves(hist, save_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(hist["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, hist["train_loss"], label="Train Loss")
    axes[0].plot(epochs, hist["fer_val_loss"], label="FER Val Loss")
    axes[0].plot(epochs, hist["kdef_val_loss"], label="KDEF Val Loss")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, hist["train_accuracy"], label="Train Acc")
    axes[1].plot(epochs, hist["fer_val_accuracy"], label="FER Val Acc")
    axes[1].plot(epochs, hist["kdef_val_accuracy"], label="KDEF Val Acc")
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, hist["fer_val_macro_f1"], label="FER Val F1")
    axes[2].plot(epochs, hist["kdef_val_macro_f1"], label="KDEF Val F1")
    axes[2].plot(epochs, hist["joint_validation_score"], label="Joint Score", linewidth=2, linestyle="--")
    axes[2].set_title(f"{title} — Domain Macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def save_confusion_matrix(cm, accuracy, save_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=11)
    ax.set_yticklabels(CLASSES, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"{title}\nAccuracy: {accuracy*100:.1f}%", fontsize=11)
    thresh = cm.max() / 2.0
    for i in range(4):
        for j in range(4):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=13, fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150)
    plt.close(fig)


def evaluate_domain(model, X, y, paths, exp_dir: Path, domain_tag: str):
    probs = model.predict(X, batch_size=128, verbose=0)
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == y))
    correct_cnt = int(np.sum(preds == y))
    incorrect_cnt = int(len(y) - correct_cnt)
    cm = confusion_matrix(y, preds, labels=range(4))
    rep = classification_report(y, preds, target_names=CLASSES, digits=4, zero_division=0)
    prec, rec, f1, sup = precision_recall_fscore_support(y, preds, labels=range(4), zero_division=0)
    wf1 = float(np.average(f1, weights=sup))

    save_confusion_matrix(cm, acc, exp_dir / f"{domain_tag}_confusion_matrix.png", f"{exp_dir.name} — {domain_tag.upper()}")

    with open(exp_dir / f"{domain_tag}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Experiment: {exp_dir.name} | Domain: {domain_tag}\n")
        f.write(f"Samples: {len(y)} (correct={correct_cnt}, incorrect={incorrect_cnt})\n")
        f.write(f"Accuracy: {acc*100:.2f}% | Macro-F1: {np.mean(f1):.4f} | Weighted-F1: {wf1:.4f}\n\n")
        f.write(rep)
        f.write(f"\nConfusion Matrix:\n{np.array2string(cm)}\n")

    with open(exp_dir / f"{domain_tag}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "true_label", "predicted_label", "correct", "confidence"])
        w.writeheader()
        for p, ti, pi, pr in zip(paths, y, preds, probs):
            w.writerow({
                "image_path": p,
                "true_label": CLASSES[int(ti)],
                "predicted_label": CLASSES[int(pi)],
                "correct": int(ti) == int(pi),
                "confidence": f"{float(pr[pi]):.6f}",
            })

    return {
        "samples": int(len(y)),
        "correct": correct_cnt,
        "incorrect": incorrect_cnt,
        "accuracy": round(acc, 4),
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
    }, preds


def kdef_subgroup_analysis(paths, y_true, y_pred):
    """Compute accuracy by subject, gender, and angle on KDEF test set."""
    by_gender = {"F": [], "M": []}
    by_angle = {"frontal_S": [], "non_frontal_HL_HR": []}
    by_subject = {}

    for p, yt, yp in zip(paths, y_true, y_pred):
        fname = Path(p).name.upper()
        gender = fname[1]
        subj = fname[1:4]
        angle = "frontal_S" if fname[6] == "S" else "non_frontal_HL_HR"
        ok = int(yt == yp)
        by_gender.setdefault(gender, []).append(ok)
        by_angle[angle].append(ok)
        by_subject.setdefault(subj, []).append(ok)

    return {
        "by_gender": {k: {"n": len(v), "acc": round(float(np.mean(v)), 4)} for k, v in by_gender.items()},
        "by_angle": {k: {"n": len(v), "acc": round(float(np.mean(v)), 4)} for k, v in by_angle.items()},
        "by_subject": {k: {"n": len(v), "acc": round(float(np.mean(v)), 4)} for k, v in sorted(by_subject.items())},
    }


def measure_latency(model, n_runs=100):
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


def run_single_experiment(exp_name: str, mode: str, seed: int = SEED, custom_dir: Path = None):
    set_seeds(seed)
    exp_dir = custom_dir if custom_dir else (EXP_F_DIR / exp_name)
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n============================================================")
    print(f"  Running {exp_name} (mode={mode}, seed={seed})")
    print(f"============================================================")

    (X_fer_tr, y_fer_tr), (X_fer_va, y_fer_va), (X_fer_te, y_fer_te, fer_te_paths) = load_fer_split()
    (X_kdef_tr, y_kdef_tr, _), (X_kdef_va, y_kdef_va, _), (X_kdef_te, y_kdef_te, kdef_te_paths) = load_kdef_split()

    steps_per_epoch = int(np.ceil((len(X_fer_tr) + len(X_kdef_tr)) / BATCH_SIZE))  # 273
    seq = JointDatasetSequence(
        X_fer_tr, y_fer_tr, X_kdef_tr, y_kdef_tr,
        mode=mode, batch_size=BATCH_SIZE, steps_per_epoch=steps_per_epoch, seed=seed,
    )

    # Fresh load of D2 checkpoint + verify L2 active + fresh Adam optimizer
    model = tf.keras.models.load_model(str(D2_CKPT), compile=False)
    l2_count = sum(1 for l in model.layers if hasattr(l, "kernel_regularizer") and l.kernel_regularizer is not None)
    print(f"Loaded D2 checkpoint: params={model.count_params():,}, L2-regularized layers={l2_count}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=INITIAL_LR),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    val_cb = MultiDatasetValidationCallback(
        X_fer_va, y_fer_va, X_kdef_va, y_kdef_va, exp_dir=exp_dir,
        patience_es=10, patience_lr=4, lr_factor=0.5, min_lr=1e-6,
    )

    model.fit(seq, epochs=MAX_EPOCHS, callbacks=[val_cb], verbose=0)
    save_joint_curves(val_cb.history_log, exp_dir / "training_curves.png", exp_name)

    # Load frozen best checkpoint for final evaluation
    best_model = tf.keras.models.load_model(str(exp_dir / "best_model.h5"), compile=False)
    fer_res, _ = evaluate_domain(best_model, X_fer_te, y_fer_te, fer_te_paths, exp_dir, "fer2013")
    kdef_res, kdef_preds = evaluate_domain(best_model, X_kdef_te, y_kdef_te, kdef_te_paths, exp_dir, "kdef")
    subgroups = kdef_subgroup_analysis(kdef_te_paths, y_kdef_te, kdef_preds)
    latency = measure_latency(best_model)
    size_mb = round((exp_dir / "best_model.h5").stat().st_size / (1024 * 1024), 2)

    bal_acc = round((fer_res["accuracy"] + kdef_res["accuracy"]) / 2.0, 4)
    bal_f1 = round((fer_res["macro_f1"] + kdef_res["macro_f1"]) / 2.0, 4)
    hmean_f1 = round((2 * fer_res["macro_f1"] * kdef_res["macro_f1"]) / max(fer_res["macro_f1"] + kdef_res["macro_f1"], 1e-12), 4)
    worst_f1 = round(min(fer_res["macro_f1"], kdef_res["macro_f1"]), 4)

    total_exp = seq.total_fer_exposures + seq.total_kdef_exposures
    sampling_stats = {
        "steps_per_epoch": steps_per_epoch,
        "epochs_completed": len(val_cb.history_log["train_loss"]),
        "total_optimizer_updates": steps_per_epoch * len(val_cb.history_log["train_loss"]),
        "best_epoch": val_cb.best_epoch,
        "best_joint_validation_score": round(val_cb.best_score, 4),
        "total_fer_exposures": seq.total_fer_exposures,
        "total_kdef_exposures": seq.total_kdef_exposures,
        "actual_fer_proportion": round(seq.total_fer_exposures / max(total_exp, 1), 4),
        "actual_kdef_proportion": round(seq.total_kdef_exposures / max(total_exp, 1), 4),
        "kdef_exposures_per_epoch": round(seq.total_kdef_exposures / max(len(val_cb.history_log["train_loss"]), 1), 1),
        "effective_class_distribution": dict(seq.effective_class_counts),
    }

    summary = {
        "experiment": exp_name,
        "mode": mode,
        "seed": seed,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_params": int(best_model.count_params()),
        "model_size_mb": size_mb,
        "latency": latency,
        "sampling_stats": sampling_stats,
        "validation_at_best_epoch": {
            "fer_val_accuracy": round(val_cb.history_log["fer_val_accuracy"][val_cb.best_epoch - 1], 4),
            "fer_val_macro_f1": round(val_cb.history_log["fer_val_macro_f1"][val_cb.best_epoch - 1], 4),
            "kdef_val_accuracy": round(val_cb.history_log["kdef_val_accuracy"][val_cb.best_epoch - 1], 4),
            "kdef_val_macro_f1": round(val_cb.history_log["kdef_val_macro_f1"][val_cb.best_epoch - 1], 4),
            "joint_validation_score": round(val_cb.best_score, 4),
            "harmonic_mean_f1": round(val_cb.history_log["harmonic_mean_f1"][val_cb.best_epoch - 1], 4),
            "worst_domain_f1": round(val_cb.history_log["worst_domain_f1"][val_cb.best_epoch - 1], 4),
        },
        "fer2013_eval": fer_res,
        "kdef_eval": kdef_res,
        "kdef_subgroups": subgroups,
        "domain_balanced": {
            "balanced_domain_accuracy": bal_acc,
            "balanced_domain_macro_f1": bal_f1,
            "harmonic_mean_macro_f1": hmean_f1,
            "worst_domain_macro_f1": worst_f1,
        },
    }
    with open(exp_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n[DONE {exp_name}] Best Ep={val_cb.best_epoch} | "
        f"FER Acc={fer_res['accuracy']*100:.2f}% F1={fer_res['macro_f1']:.4f} | "
        f"KDEF Acc={kdef_res['accuracy']*100:.2f}% F1={kdef_res['macro_f1']:.4f} | "
        f"DomainBal Acc={bal_acc*100:.2f}% F1={bal_f1:.4f}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["F1", "F2", "F3", "all"], default="all")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--custom-name", type=str, default=None)
    args = parser.parse_args()

    EXP_F_DIR.mkdir(parents=True, exist_ok=True)
    experiments = [
        ("F1", "joint_fer_kdef_natural", "natural"),
        ("F2", "joint_fer_kdef_75_25", "75_25"),
        ("F3", "joint_fer_kdef_50_50", "50_50"),
    ]
    for key, name, mode in experiments:
        if args.only in ("all", key):
            run_name = args.custom_name if args.custom_name else name
            run_single_experiment(run_name, mode, seed=args.seed)


if __name__ == "__main__":
    main()
