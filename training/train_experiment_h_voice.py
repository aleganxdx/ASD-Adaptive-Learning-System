import argparse
import csv
import gc
import json
import math
import os
import random
import time
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForSequenceClassification,
    get_cosine_schedule_with_warmup,
)

SEED = 20261127
EMOTIONS = ["angry", "happy", "neutral", "sad"]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}
ID_TO_EMOTION = {i: e for i, e in enumerate(EMOTIONS)}

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "voice", "manifests")
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "model", "experiment_h")
BASE_MODEL_ID = "superb/wav2vec2-base-superb-er"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_manifest(csv_path: str, datasets_filter: set[str] | None = None) -> list[dict]:
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if datasets_filter is None or r["dataset"] in datasets_filter:
                rows.append(r)
    return rows


class VoiceEmotionDataset(Dataset):
    def __init__(self, rows: list[dict], max_duration_sec: float = 4.0, augment: bool = False, seed: int = SEED):
        self.rows = rows
        self.max_len = int(max_duration_sec * 16000)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        abs_path = os.path.join(PROJECT_ROOT, row["audio_path"])
        data, sr = sf.read(abs_path, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != 16000:
            g = math.gcd(16000, int(sr))
            data = resample_poly(data.astype(np.float32), 16000 // g, int(sr) // g).astype(np.float32)
        else:
            data = data.astype(np.float32)

        if len(data) > self.max_len:
            if self.augment:
                start = int(self.rng.integers(0, len(data) - self.max_len + 1))
                data = data[start : start + self.max_len]
            else:
                data = data[: self.max_len]

        if self.augment and self.rng.random() < 0.5:
            gain_db = float(self.rng.uniform(-3.0, 3.0))
            data = data * (10.0 ** (gain_db / 20.0))
            if self.rng.random() < 0.5:
                rms = float(np.sqrt(np.mean(np.square(data)))) + 1e-8
                snr_db = float(self.rng.uniform(22.0, 32.0))
                noise_std = rms / (10.0 ** (snr_db / 20.0))
                data = data + self.rng.normal(0.0, noise_std, size=data.shape).astype(np.float32)
            data = np.clip(data, -1.0, 1.0).astype(np.float32)

        return data, int(row["label_id"])


def make_collate_fn(feature_extractor):
    def collate(batch):
        waves = [b[0] for b in batch]
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        inputs = feature_extractor(waves, sampling_rate=16000, return_tensors="pt", padding=True)
        return inputs["input_values"], inputs.get("attention_mask"), labels

    return collate


def load_canonical_superb_model():
    from huggingface_hub import snapshot_download
    resolved_path = BASE_MODEL_ID if os.path.isdir(BASE_MODEL_ID) else snapshot_download(BASE_MODEL_ID, local_files_only=True)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(resolved_path, local_files_only=True)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(resolved_path, local_files_only=True)

    # Remap classifier head from SUPERB {0:'neu', 1:'hap', 2:'ang', 3:'sad'}
    # to canonical {0:'angry', 1:'happy', 2:'neutral', 3:'sad'}
    superb_to_canon = {2: 0, 1: 1, 0: 2, 3: 3}
    old_w = model.classifier.weight.data.clone()
    old_b = model.classifier.bias.data.clone()
    new_w = torch.zeros_like(old_w)
    new_b = torch.zeros_like(old_b)
    for src_idx, dst_idx in superb_to_canon.items():
        new_w[dst_idx] = old_w[src_idx]
        new_b[dst_idx] = old_b[src_idx]
    model.classifier.weight.data.copy_(new_w)
    model.classifier.bias.data.copy_(new_b)

    model.config.id2label = {i: e for i, e in enumerate(EMOTIONS)}
    model.config.label2id = {e: i for i, e in enumerate(EMOTIONS)}
    return model, feature_extractor


def configure_trainable_layers(model, mode: str):
    for p in model.parameters():
        p.requires_grad = False

    if mode == "frozen":
        for p in model.projector.parameters():
            p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True
    elif mode == "partial_top4":
        model.freeze_feature_encoder()
        # Unfreeze top 4 transformer layers (8..11) + encoder layer_norm + projector + classifier
        for idx in [8, 9, 10, 11]:
            for p in model.wav2vec2.encoder.layers[idx].parameters():
                p.requires_grad = True
        for p in model.wav2vec2.encoder.layer_norm.parameters():
            p.requires_grad = True
        for p in model.projector.parameters():
            p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def compute_class_weights(rows: list[dict], device: torch.device) -> torch.Tensor:
    counts = Counter(int(r["label_id"]) for r in rows)
    total = len(rows)
    weights = [total / (len(EMOTIONS) * counts[i]) for i in range(len(EMOTIONS))]
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, use_amp: bool):
    model.eval()
    total_loss = 0.0
    n_samples = 0
    y_true, y_pred = [], []
    for input_values, attention_mask, labels in loader:
        input_values = input_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(input_values=input_values, attention_mask=attention_mask)
            loss = criterion(out.logits, labels)
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        n_samples += bs
        preds = torch.argmax(out.logits, dim=-1).detach().cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(labels.detach().cpu().numpy().tolist())

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return total_loss / max(1, n_samples), acc, macro_f1


def run_experiment(
    exp_name: str,
    datasets_filter: set[str] | None,
    mode: str,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
    max_duration_sec: float,
    augment: bool,
    patience: int = 3,
):
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_rows = load_manifest(os.path.join(MANIFEST_DIR, "train.csv"), datasets_filter)
    val_rows = load_manifest(os.path.join(MANIFEST_DIR, "validation.csv"), datasets_filter)

    out_dir = os.path.join(OUTPUT_ROOT, exp_name)
    os.makedirs(out_dir, exist_ok=True)

    model, feature_extractor = load_canonical_superb_model()
    trainable_params, total_params = configure_trainable_layers(model, mode)
    if mode != "frozen" and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)

    print(f"\n=== Starting {exp_name} ({mode}) ===")
    print(f"Device: {device} | AMP: {use_amp} | Train: {len(train_rows)} | Val: {len(val_rows)}")
    print(f"Trainable params: {trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.2f}%)")

    train_ds = VoiceEmotionDataset(train_rows, max_duration_sec=max_duration_sec, augment=augment, seed=SEED)
    val_ds = VoiceEmotionDataset(val_rows, max_duration_sec=max_duration_sec, augment=False, seed=SEED)
    collate_fn = make_collate_fn(feature_extractor)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    class_weights = compute_class_weights(train_rows, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and ("classifier" in n or "projector" in n)]
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and not ("classifier" in n or "projector" in n)]

    param_groups = [{"params": head_params, "lr": head_lr}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = steps_per_epoch * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_seen = 0
        y_tr, y_pr = [], []

        for step, (input_values, attention_mask, labels) in enumerate(train_loader, start=1):
            input_values = input_values.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(input_values=input_values, attention_mask=attention_mask)
                loss = criterion(out.logits, labels) / grad_accum

            scaler.scale(loss).backward()
            bs = labels.size(0)
            running_loss += float(loss.item() * grad_accum) * bs
            n_seen += bs
            y_pr.extend(torch.argmax(out.logits, dim=-1).detach().cpu().numpy().tolist())
            y_tr.extend(labels.detach().cpu().numpy().tolist())

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(1, n_seen)
        train_acc = float(accuracy_score(y_tr, y_pr))
        train_f1 = float(f1_score(y_tr, y_pr, average="macro", zero_division=0))
        val_loss, val_acc, val_f1 = evaluate_loader(model, val_loader, criterion, device, use_amp)
        ep_sec = time.time() - ep_t0

        row_log = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "train_macro_f1": round(train_f1, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(row_log)
        print(f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} acc={train_acc:.4f} f1={train_f1:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f} | {ep_sec:.1f}s")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            no_improve = 0
            model.save_pretrained(out_dir)
            feature_extractor.save_pretrained(out_dir)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_macro_f1={best_val_f1:.4f})")
                break

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_sec = time.time() - t_start
    with open(os.path.join(out_dir, "training_history.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "experiment": exp_name,
        "mode": mode,
        "base_model": BASE_MODEL_ID,
        "datasets": sorted(datasets_filter) if datasets_filter else ["crema_d", "ravdess"],
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "total_train_sec": round(total_sec, 1),
        "device": str(device),
        "class_weights": [round(float(w), 4) for w in class_weights.detach().cpu().tolist()],
    }
    with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["h1", "h2", "h3", "all"], required=True)
    args = parser.parse_args()

    exps = ["h1", "h2", "h3"] if args.experiment == "all" else [args.experiment]
    results = []
    for e in exps:
        if e == "h1":
            results.append(run_experiment(
                exp_name="h1_wav2vec2_crema_frozen",
                datasets_filter={"crema_d"},
                mode="frozen",
                epochs=12,
                batch_size=8,
                grad_accum=2,
                head_lr=1e-3,
                backbone_lr=0.0,
                weight_decay=1e-4,
                max_duration_sec=4.0,
                augment=False,
                patience=4,
            ))
        elif e == "h2":
            results.append(run_experiment(
                exp_name="h2_wav2vec2_crema_partial_ft",
                datasets_filter={"crema_d"},
                mode="partial_top4",
                epochs=8,
                batch_size=4,
                grad_accum=4,
                head_lr=2e-4,
                backbone_lr=3e-5,
                weight_decay=0.01,
                max_duration_sec=4.0,
                augment=True,
                patience=3,
            ))
        elif e == "h3":
            results.append(run_experiment(
                exp_name="h3_wav2vec2_joint_crema_ravdess",
                datasets_filter={"crema_d", "ravdess"},
                mode="partial_top4",
                epochs=8,
                batch_size=4,
                grad_accum=4,
                head_lr=2e-4,
                backbone_lr=3e-5,
                weight_decay=0.01,
                max_duration_sec=4.0,
                augment=True,
                patience=3,
            ))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
