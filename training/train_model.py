"""Train a candidate four-class facial-emotion model.

Uses a stratified Keras validation split from dataset/train and never reads
dataset/test during fitting or checkpoint selection. The trained candidate is
saved separately so the current production model is preserved.
"""

from pathlib import Path
import argparse
import csv

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import callbacks, layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator


ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "dataset" / "train"
TEST_DIR = ROOT / "dataset" / "test"  # Reserved for final evaluation only.
MODEL_SAVE_PATH = ROOT / "model" / "emotion_model_candidate.h5"

IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 50
VALIDATION_SPLIT = 0.2
SEED = 20261025
EXPECTED_CLASSES = ["angry", "happy", "neutral", "sad"]


def _residual_block(x, filters, dropout_rate):
    """Small residual unit suited to low-resolution FER-style images."""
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


def build_residual_cnn():
    """Build a stronger CNN without relying on downloaded pretrained weights."""
    inputs = layers.Input(shape=(48, 48, 1))
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    for filters, dropout in ((32, 0.08), (64, 0.12), (128, 0.18)):
        x = _residual_block(x, filters, dropout)
        x = layers.MaxPooling2D(2)(x)
    x = _residual_block(x, 192, 0.20)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(len(EXPECTED_CLASSES), activation="softmax")(x)
    return models.Model(inputs, outputs, name="residual_fer_cnn")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-dir", type=Path, default=TRAIN_DIR,
        help="Training folder; use dataset/train_clean after running the cleanup tool.",
    )
    args = parser.parse_args()
    train_dir = args.train_dir.resolve()
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training data folder not found: {train_dir}")
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Reserved final test folder not found: {TEST_DIR}")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.06,
        height_shift_range=0.06,
        horizontal_flip=True,
        zoom_range=0.06,
        validation_split=VALIDATION_SPLIT,
    )
    validation_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=VALIDATION_SPLIT,
    )

    train_generator = train_datagen.flow_from_directory(
        str(train_dir), target_size=IMG_SIZE, color_mode="grayscale",
        batch_size=BATCH_SIZE, class_mode="categorical", shuffle=True,
        subset="training", seed=SEED,
    )
    validation_generator = validation_datagen.flow_from_directory(
        str(train_dir), target_size=IMG_SIZE, color_mode="grayscale",
        batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False,
        subset="validation", seed=SEED,
    )

    actual_classes = list(train_generator.class_indices)
    if actual_classes != EXPECTED_CLASSES:
        raise ValueError(
            f"Expected alphabetical class folders {EXPECTED_CLASSES}, found {actual_classes}"
        )
    if train_generator.class_indices != validation_generator.class_indices:
        raise ValueError("Training and validation class mappings do not match")

    labels = train_generator.classes
    weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(labels), y=labels
    )
    class_weights = {int(label): float(weight)
                     for label, weight in zip(np.unique(labels), weights)}
    print(f"Class mapping: {train_generator.class_indices}")
    print(f"Training data: {train_dir}")
    print(f"Training images: {train_generator.samples}; validation images: {validation_generator.samples}")
    print(f"Class weights: {class_weights}")
    print(f"Final test folder is reserved and will not be used during fitting: {TEST_DIR}")

    model = build_residual_cnn()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    training_callbacks = [
        callbacks.ModelCheckpoint(
            str(MODEL_SAVE_PATH), monitor="val_loss", mode="min",
            save_best_only=True, verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=10,
            restore_best_weights=True, verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4,
            min_lr=1e-6, verbose=1,
        ),
    ]
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        class_weight=class_weights,
        callbacks=training_callbacks,
    )
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    # Export validation-only errors to guide data review without repeatedly
    # using dataset/test for model selection.
    validation_generator.reset()
    validation_probabilities = model.predict(validation_generator, verbose=1)
    true_indices = validation_generator.classes
    predicted_indices = np.argmax(validation_probabilities, axis=1)
    class_names = list(validation_generator.class_indices)
    report_dir = ROOT / "eval_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    validation_csv = report_dir / "facial_emotion_validation_predictions.csv"
    with validation_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = ["image_path", "true_label", "predicted_label", "correct", "confidence"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for path, true_idx, pred_idx, probabilities in zip(
            validation_generator.filepaths, true_indices, predicted_indices,
            validation_probabilities,
        ):
            writer.writerow({
                "image_path": path,
                "true_label": class_names[int(true_idx)],
                "predicted_label": class_names[int(pred_idx)],
                "correct": int(true_idx) == int(pred_idx),
                "confidence": f"{float(probabilities[pred_idx]):.6f}",
            })

    validation_report = classification_report(
        true_indices, predicted_indices, target_names=class_names, digits=4,
        zero_division=0,
    )
    validation_matrix = confusion_matrix(
        true_indices, predicted_indices, labels=range(len(class_names)),
    )
    validation_report_path = report_dir / "facial_emotion_validation_report.txt"
    with validation_report_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Validation samples: {len(true_indices)}\n")
        handle.write(f"Selected checkpoint epoch (minimum val_loss): {best_epoch}\n\n")
        handle.write(validation_report)
        handle.write("\n\nConfusion matrix (rows=true, columns=predicted)\n")
        handle.write(f"Class order: {class_names}\n")
        handle.write(np.array2string(validation_matrix))

    print(f"Candidate saved to: {MODEL_SAVE_PATH}")
    print(f"Best validation-loss epoch: {best_epoch}")
    print(f"Validation predictions saved to: {validation_csv}")
    print(f"Validation metrics saved to: {validation_report_path}")
    print("Use validation metrics for tuning; reserve a new untouched dataset for final evaluation.")


if __name__ == "__main__":
    main()
