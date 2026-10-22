"""
eval_facial_emotion.py — Facial Emotion Classification Evaluation
==================================================================
Category: Measured on labelled data  (requires dataset)
          OR: Not evaluated (blocked — no labelled dataset found)

This script evaluates the production facial emotion model loaded via
emotion_engine.py against a labelled test dataset.

Expected dataset structure (FER-compatible, 4 classes):
  eval_data/facial/
    angry/    ← grayscale or color face images (JPG/PNG)
    happy/
    neutral/
    sad/

If no images are found in the expected directory, this script:
  - Clearly reports the evaluation as BLOCKED
  - Reports 0 usable samples per class
  - Generates an empty CSV and placeholder confusion matrix image
  - Provides instructions for placing a compatible dataset

Actual model accuracy is NOT reported unless real labelled images exist.

Run:
    python tools/eval_facial_emotion.py [--dataset /path/to/dataset]

Or via pytest (runs only the structural/unit tests):
    pytest tools/eval_facial_emotion.py::TestFacialEmotionModelStructure -v
"""

import os
import sys
import csv
import json
import argparse
import unittest
from datetime import datetime

import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "eval_reports")
DEFAULT_DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "eval_data", "facial")
PREDICTION_CSV   = os.path.join(REPORT_DIR, "facial_emotion_predictions.csv")
CLASSIFICATION_REPORT_TXT = os.path.join(REPORT_DIR, "facial_emotion_classification_report.txt")
CONFUSION_MATRIX_PNG = os.path.join(REPORT_DIR, "facial_emotion_confusion_matrix.png")

# Model class order from config.py: Index 0→Angry, 1→Happy, 2→Neutral, 3→Sad
CLASS_NAMES = ["Angry", "Happy", "Neutral", "Sad"]
MIN_SAMPLES_PER_CLASS = 10  # Warn if fewer than this in any class


# ── Dataset scanning ──────────────────────────────────────────────────────────

def scan_dataset(dataset_dir):
    """
    Scan the dataset directory for labelled images.
    Returns:
        images: list of (abs_path, class_name) tuples
        class_counts: dict of class_name → count
        missing_classes: list of classes with 0 images
    """
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    images = []
    class_counts = {c: 0 for c in CLASS_NAMES}
    missing_classes = []

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(dataset_dir, class_name.lower())
        if not os.path.isdir(class_dir):
            missing_classes.append(class_name)
            continue
        for fname in os.listdir(class_dir):
            ext = os.path.splitext(fname)[1].lower()
            if ext in image_extensions:
                images.append((os.path.join(class_dir, fname), class_name))
                class_counts[class_name] += 1

    return images, class_counts, missing_classes


# ── Model evaluation ──────────────────────────────────────────────────────────

def run_facial_evaluation(dataset_dir):
    """
    Run the facial emotion classification evaluation.
    Returns a result dict with all metrics or a blocked status.
    """
    os.makedirs(REPORT_DIR, exist_ok=True)
    eval_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Scan dataset
    images, class_counts, missing_classes = scan_dataset(dataset_dir)
    total_samples = len(images)

    if total_samples == 0:
        _write_blocked_report(eval_date, dataset_dir, class_counts, missing_classes)
        return {
            "status": "BLOCKED",
            "reason": "No labelled images found in dataset directory",
            "dataset_dir": dataset_dir,
            "class_counts": class_counts,
            "missing_classes": missing_classes,
        }

    print(f"[INFO] Found {total_samples} labelled images across {len(CLASS_NAMES)} classes")
    for cls, cnt in class_counts.items():
        warn = " ⚠️  INSUFFICIENT (<10)" if cnt < MIN_SAMPLES_PER_CLASS else ""
        print(f"       {cls}: {cnt} images{warn}")

    # Load model (uses existing production model, no changes)
    print("[INFO] Loading production emotion model via emotion_engine.py ...")
    import cv2
    from emotion_engine import preprocess_face, predict_fast
    from config import EMOTIONS

    # Run inference
    y_true = []
    y_pred = []
    predictions_rows = []
    errors = []

    print(f"[INFO] Running inference on {total_samples} images...")
    for img_path, true_label in images:
        try:
            img = cv2.imread(img_path)
            if img is None:
                errors.append({"path": img_path, "error": "cv2.imread returned None"})
                continue
            if img.shape[0] < 10 or img.shape[1] < 10:
                errors.append({"path": img_path, "error": "Image too small (<10px)"})
                continue

            inp    = preprocess_face(img)
            probs  = predict_fast(inp)
            pred_idx  = int(np.argmax(probs))
            pred_conf = float(probs[pred_idx])
            pred_label = EMOTIONS[pred_idx]

            y_true.append(true_label)
            y_pred.append(pred_label)

            predictions_rows.append({
                "image_path":   img_path,
                "true_label":   true_label,
                "pred_label":   pred_label,
                "correct":      true_label == pred_label,
                "confidence":   round(pred_conf * 100, 1),
                "angry_prob":   round(float(probs[0]) * 100, 1),
                "happy_prob":   round(float(probs[1]) * 100, 1),
                "neutral_prob": round(float(probs[2]) * 100, 1),
                "sad_prob":     round(float(probs[3]) * 100, 1),
                "note":         "Measured on labelled data",
            })
        except Exception as e:
            errors.append({"path": img_path, "error": str(e)})

    if not y_true:
        _write_blocked_report(eval_date, dataset_dir, class_counts, missing_classes,
                              reason="All images failed during inference")
        return {"status": "BLOCKED", "reason": "All images failed during inference"}

    # Compute metrics using sklearn
    from sklearn.metrics import (
        classification_report, confusion_matrix, accuracy_score
    )

    acc = accuracy_score(y_true, y_pred)
    report_str = classification_report(y_true, y_pred, labels=CLASS_NAMES,
                                       target_names=CLASS_NAMES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)

    # Write classification report
    with open(CLASSIFICATION_REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("Facial Emotion Classification Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Evaluation Date:    {eval_date}\n")
        f.write(f"Model Path:         {os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model', 'emotion_model.h5'))}\n")
        f.write(f"Class Mapping:      {dict(enumerate(EMOTIONS))}\n")
        f.write(f"Total Samples:      {len(y_true)}\n")
        f.write(f"Overall Accuracy:   {acc*100:.2f}%\n")
        f.write(f"Result Category:    Measured on labelled data\n\n")
        f.write("Per-Class Counts:\n")
        for cls, cnt in class_counts.items():
            warn = " [INSUFFICIENT]" if cnt < MIN_SAMPLES_PER_CLASS else ""
            f.write(f"  {cls}: {cnt}{warn}\n")
        f.write("\n")
        f.write(report_str)
        if errors:
            f.write(f"\nFailed images: {len(errors)}\n")
            for err in errors[:20]:
                f.write(f"  {err['path']}: {err['error']}\n")

    print(f"\n[Classification Report]\n{report_str}")
    print(f"Overall Accuracy: {acc*100:.2f}%  (Measured on labelled data)")

    # Write predictions CSV
    csv_fields = [
        "image_path", "true_label", "pred_label", "correct",
        "confidence", "angry_prob", "happy_prob", "neutral_prob", "sad_prob", "note"
    ]
    with open(PREDICTION_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(predictions_rows)
    print(f"[INFO] Per-sample predictions → {PREDICTION_CSV}")

    # Plot confusion matrix
    _plot_confusion_matrix(cm, CLASS_NAMES, acc, eval_date)

    return {
        "status": "MEASURED",
        "accuracy": round(acc * 100, 2),
        "total_samples": len(y_true),
        "class_counts": class_counts,
        "failed_images": len(errors),
        "report_txt": CLASSIFICATION_REPORT_TXT,
        "confusion_matrix_png": CONFUSION_MATRIX_PNG,
        "predictions_csv": PREDICTION_CSV,
    }


def _plot_confusion_matrix(cm, class_names, accuracy, eval_date):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=11)
        ax.set_yticklabels(class_names, fontsize=11)
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True", fontsize=12)
        ax.set_title(
            f"Facial Emotion Confusion Matrix\n"
            f"Accuracy: {accuracy*100:.1f}%  |  {eval_date}",
            fontsize=11
        )
        thresh = cm.max() / 2.0
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, str(cm[i, j]),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(CONFUSION_MATRIX_PNG, dpi=150)
        plt.close(fig)
        print(f"[INFO] Confusion matrix → {CONFUSION_MATRIX_PNG}")
    except ImportError:
        print("[WARNING] matplotlib not available. Confusion matrix image not generated.")
        print("          Install with: pip install matplotlib")


def _write_blocked_report(eval_date, dataset_dir, class_counts, missing_classes,
                           reason=None):
    os.makedirs(REPORT_DIR, exist_ok=True)

    instructions = f"""
Facial Emotion Classification Evaluation — BLOCKED
===================================================
Evaluation Date: {eval_date}
Result Category: Not evaluated (blocked — no labelled dataset found)

Reason: {reason or "No labelled images found in the expected directory."}

Expected Dataset Directory:
  {os.path.abspath(dataset_dir)}

Expected Structure:
  eval_data/
  └── facial/
      ├── angry/     ← grayscale or BGR face images (JPG/PNG)
      ├── happy/
      ├── neutral/
      └── sad/

Instructions:
  1. Download a compatible facial emotion dataset (e.g. FER2013 test split,
     RAF-DB, AffectNet subset, or your own labelled images).
  2. Ensure images contain cropped face regions only.
  3. Place images into the four class directories above using lowercase names.
  4. Aim for at least {MIN_SAMPLES_PER_CLASS} images per class for meaningful results.
  5. Re-run:  python tools/eval_facial_emotion.py

Missing class directories: {missing_classes if missing_classes else "None (dirs exist but empty)"}
Class counts found:         {class_counts}

WARNING: Do NOT use model's own predictions as ground-truth labels.
         Use only externally labelled images from a proper test set.
         Do NOT report accuracy values based on training or validation data.
"""
    with open(CLASSIFICATION_REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(instructions)
    print(instructions)

    # Write empty predictions CSV
    with open(PREDICTION_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_path", "true_label", "pred_label", "correct",
            "confidence", "note"
        ])
        writer.writeheader()

    print(f"[INFO] Blocked evaluation report → {CLASSIFICATION_REPORT_TXT}")


# ── Unit tests for model structure (always runnable) ─────────────────────────

class TestFacialEmotionModelStructure(unittest.TestCase):
    """
    Category: Verified by automated test

    These tests verify the production model loads correctly and the
    preprocessing pipeline handles valid face inputs without crashing.
    They do NOT verify classification accuracy.
    """

    @classmethod
    def setUpClass(cls):
        from emotion_engine import preprocess_face, predict_fast
        from config import MODEL_PATH, EMOTIONS
        cls.preprocess_face = staticmethod(preprocess_face)
        cls.predict_fast    = staticmethod(predict_fast)
        cls.model_path      = MODEL_PATH
        cls.emotions        = EMOTIONS

    def test_model_file_exists(self):
        """Production model file must exist at the configured path."""
        self.assertTrue(os.path.isfile(self.model_path),
            f"Model file not found: {self.model_path}")

    def test_model_outputs_four_classes(self):
        """Model must produce exactly 4 output probabilities."""
        import cv2
        fake_face = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        inp   = self.preprocess_face(fake_face)
        probs = self.predict_fast(inp)
        self.assertEqual(len(probs), 4,
            "Model must output 4 class probabilities")

    def test_output_probabilities_sum_to_one(self):
        """Output probabilities must sum to ~1.0 (softmax)."""
        import cv2
        fake_face = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        inp   = self.preprocess_face(fake_face)
        probs = self.predict_fast(inp)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=3,
            msg="Probabilities must sum to 1.0 (softmax)")

    def test_output_probabilities_in_range_0_1(self):
        """All output probabilities must be in [0, 1]."""
        import cv2
        fake_face = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        inp   = self.preprocess_face(fake_face)
        probs = self.predict_fast(inp)
        for p in probs:
            self.assertGreaterEqual(float(p), 0.0)
            self.assertLessEqual(float(p), 1.0)

    def test_class_mapping_matches_config(self):
        """EMOTIONS list from config must have exactly 4 entries."""
        self.assertEqual(len(self.emotions), 4,
            "EMOTIONS must have 4 entries: Angry, Happy, Neutral, Sad")
        self.assertEqual(self.emotions, ["Angry", "Happy", "Neutral", "Sad"],
            "EMOTIONS order must be [Angry, Happy, Neutral, Sad]")

    def test_preprocessing_does_not_crash_on_valid_input(self):
        """preprocess_face must return a valid array on a face-shaped input."""
        import cv2
        face = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
        inp = self.preprocess_face(face)
        self.assertIsNotNone(inp)
        self.assertEqual(len(inp.shape), 4,
            "Preprocessed input must be 4D: (1, H, W, C)")

    def test_preprocessing_normalizes_to_0_1(self):
        """Preprocessed pixel values must be in [0.0, 1.0]."""
        import cv2
        face = np.full((48, 48, 3), 255, dtype=np.uint8)  # all-white
        inp = self.preprocess_face(face)
        self.assertLessEqual(float(inp.max()), 1.0 + 1e-6)
        self.assertGreaterEqual(float(inp.min()), 0.0 - 1e-6)

    def test_predict_fast_no_exception_on_random_face(self):
        """predict_fast must not raise any exception on a random face input."""
        import cv2
        for _ in range(5):
            face = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
            inp = self.preprocess_face(face)
            try:
                probs = self.predict_fast(inp)
            except Exception as e:
                self.fail(f"predict_fast raised an exception: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Facial Emotion Classification Evaluation")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_DIR,
                        help="Path to labelled dataset directory")
    parser.add_argument("--skip-unit-tests", action="store_true",
                        help="Skip model structure unit tests")
    args = parser.parse_args()

    print("=" * 60)
    print("  Facial Emotion Classification Evaluation")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print(f"  Dataset directory: {args.dataset}")
    print()

    # Run model structure tests first
    if not args.skip_unit_tests:
        print("[STEP 1/2] Running model structure unit tests...")
        loader = unittest.TestLoader()
        suite  = loader.loadTestsFromTestCase(TestFacialEmotionModelStructure)
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        passed = result.testsRun - len(result.failures) - len(result.errors)
        print(f"\nUnit Test Results: {passed}/{result.testsRun} passed")
        print()

    # Run evaluation
    print("[STEP 2/2] Running classification evaluation...")
    result_dict = run_facial_evaluation(args.dataset)

    print("\n=== Summary ===")
    if result_dict["status"] == "BLOCKED":
        print("Status: NOT EVALUATED (blocked)")
        print(f"Reason: {result_dict['reason']}")
        print("\nTo run the real evaluation, place a labelled test dataset at:")
        print(f"  {os.path.abspath(DEFAULT_DATASET_DIR)}")
        print("  Structure: angry/ happy/ neutral/ sad/ subdirectories")
    else:
        print(f"Status: MEASURED on labelled data")
        print(f"Accuracy: {result_dict['accuracy']}%")
        print(f"Samples:  {result_dict['total_samples']}")
        print(f"Errors:   {result_dict['failed_images']} images failed during inference")

    print("\nResult categories:")
    print("  • Model structure tests → Verified by automated test")
    print("  • Classification metrics → Measured on labelled data  [if dataset present]")
    print("                           → Not evaluated (blocked)    [if no dataset]")
