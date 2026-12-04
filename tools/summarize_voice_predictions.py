"""Regenerate voice metrics from a completed evaluator prediction CSV."""

import csv
from datetime import datetime
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "eval_reports" / "voice_emotion_predictions.csv"
REPORT = ROOT / "eval_reports" / "voice_emotion_classification_report.txt"
MATRIX_IMAGE = ROOT / "eval_reports" / "voice_emotion_confusion_matrix.png"
CLASSES = ["angry", "happy", "neutral", "sad"]


def main():
    with PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    measured = [row for row in rows if row.get("included", "").lower() == "true"]
    if not measured:
        raise RuntimeError(f"No measured real-model predictions in {PREDICTIONS}")

    y_true = [row["true_label"].lower() for row in measured]
    y_pred = [row["pred_label"].lower() for row in measured]
    accuracy = accuracy_score(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=CLASSES)
    class_report = classification_report(
        y_true, y_pred, labels=CLASSES, target_names=CLASSES, zero_division=0,
    )
    counts = {label: sum(row["true_label"].lower() == label for row in rows)
              for label in CLASSES}
    fallbacks = sum(row.get("is_fallback", "").lower() == "true" for row in rows)
    errors = sum(row.get("pred_label", "").upper() == "ERROR" for row in rows)
    generated = datetime.fromtimestamp(PREDICTIONS.stat().st_mtime).astimezone()

    report_text = (
        "Voice Emotion Classification Report\n"
        + "=" * 50 + "\n"
        + f"Prediction CSV timestamp: {generated:%Y-%m-%d %H:%M:%S %Z}\n"
        + "Model: superb/wav2vec2-base-superb-er\n"
        + "Dataset: CREMA-D, speaker-held-out subset\n"
        + f"Total files: {len(rows)}\n"
        + f"Real predictions included: {len(measured)}\n"
        + f"Fallbacks excluded: {fallbacks}\n"
        + f"Inference errors: {errors}\n"
        + f"Overall accuracy: {accuracy * 100:.2f}%\n"
        + f"Class counts: {counts}\n"
        + "Result category: Measured on labeled acted-speech data\n\n"
        + class_report + "\n"
        + f"Confusion matrix (rows=true, columns=predicted; order={CLASSES}):\n"
        + str(matrix) + "\n"
    )
    REPORT.write_text(report_text, encoding="utf-8")

    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(matrix, interpolation="nearest", cmap="Greens")
        fig.colorbar(image, ax=ax)
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Voice Emotion Confusion Matrix\nAccuracy: {accuracy * 100:.1f}%")
        threshold = matrix.max() / 2
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > threshold else "black")
        fig.tight_layout()
        fig.savefig(MATRIX_IMAGE, dpi=150)
        plt.close(fig)

    print(f"Report written: {REPORT}")
    if plt is not None:
        print(f"Confusion matrix written: {MATRIX_IMAGE}")
    else:
        print("Matplotlib not installed; the confusion matrix is included numerically in the report.")
    print(f"Accuracy: {accuracy * 100:.2f}% ({len(measured)} real predictions)")
    print(f"Fallbacks: {fallbacks}; inference errors: {errors}")
    print(class_report)
    print(matrix)


if __name__ == "__main__":
    main()
