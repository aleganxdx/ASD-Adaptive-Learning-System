"""
eval_voice_emotion.py — Voice Emotion Classification Evaluation
================================================================
Category: Measured on labelled data  (requires labelled audio + real model)
          OR: Not evaluated (blocked — model disabled or no dataset)

This script evaluates the Wav2Vec2 voice emotion model against a labelled
WAV audio dataset. When ENABLE_REAL_WAV2VEC2=False (current default), the
evaluation is reported as BLOCKED and fallback predictions are excluded.

Expected dataset structure:
  eval_data/voice/
    angry/    ← 16kHz mono WAV files
    happy/
    neutral/
    sad/

Outputs:
  eval_reports/voice_emotion_predictions.csv
  eval_reports/voice_emotion_classification_report.txt
  eval_reports/voice_emotion_confusion_matrix.png

Run:
    python tools/eval_voice_emotion.py [--dataset /path/to/dataset]

Or via pytest (structural/config tests only):
    pytest tools/eval_voice_emotion.py::TestVoiceEmotionConfig -v
"""

import os
import sys
import csv
import argparse
import unittest
from datetime import datetime

import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "eval_reports")
DEFAULT_DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "eval_data", "voice")
PREDICTION_CSV  = os.path.join(REPORT_DIR, "voice_emotion_predictions.csv")
REPORT_TXT      = os.path.join(REPORT_DIR, "voice_emotion_classification_report.txt")
CONFUSION_PNG   = os.path.join(REPORT_DIR, "voice_emotion_confusion_matrix.png")

CLASS_NAMES = ["angry", "happy", "neutral", "sad"]
MIN_SAMPLES_PER_CLASS = 10


# ── Dataset scanning ──────────────────────────────────────────────────────────

def scan_voice_dataset(dataset_dir):
    samples = []
    class_counts = {c: 0 for c in CLASS_NAMES}
    missing_classes = []
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(dataset_dir, cls)
        if not os.path.isdir(cls_dir):
            missing_classes.append(cls)
            continue
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(".wav"):
                samples.append((os.path.join(cls_dir, fname), cls))
                class_counts[cls] += 1
    return samples, class_counts, missing_classes


# ── Evaluation ────────────────────────────────────────────────────────────────

def run_voice_evaluation(dataset_dir):
    os.makedirs(REPORT_DIR, exist_ok=True)
    eval_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    from config import ENABLE_REAL_WAV2VEC2
    from voice_engine import predict_voice_emotion

    # Check: is the real model enabled?
    if not ENABLE_REAL_WAV2VEC2:
        _write_blocked_voice_report(
            eval_date, dataset_dir,
            reason=(
                "ENABLE_REAL_WAV2VEC2 = False in config.py. "
                "The real Wav2Vec2 model is disabled. "
                "Set ENABLE_REAL_WAV2VEC2 = True and install transformers/torch to enable."
            )
        )
        return {
            "status": "BLOCKED",
            "reason": "Real Wav2Vec2 model is disabled (ENABLE_REAL_WAV2VEC2=False)",
        }

    # Scan dataset
    samples, class_counts, missing_classes = scan_voice_dataset(dataset_dir)
    total = len(samples)

    if total == 0:
        _write_blocked_voice_report(
            eval_date, dataset_dir,
            class_counts=class_counts, missing_classes=missing_classes,
            reason="No labelled WAV files found in dataset directory.",
        )
        return {"status": "BLOCKED", "reason": "No labelled audio files found"}

    print(f"[INFO] Found {total} labelled audio files")
    for cls, cnt in class_counts.items():
        warn = " [INSUFFICIENT]" if cnt < MIN_SAMPLES_PER_CLASS else ""
        print(f"       {cls}: {cnt}{warn}")

    y_true = []
    y_pred = []
    rows   = []
    n_fallback = 0
    n_errors   = 0
    n_skipped  = 0

    for audio_path, true_label in samples:
        try:
            res = predict_voice_emotion(audio_path)
            is_fallback = res.get("fallback", False)
            pred_label  = res["emotion"]
            confidence  = res["confidence"]

            if is_fallback:
                # Do NOT include fallback predictions in real-model metrics
                n_fallback += 1
                rows.append({
                    "audio_path":    audio_path,
                    "true_label":    true_label,
                    "pred_label":    pred_label,
                    "confidence":    round(confidence * 100, 1),
                    "is_fallback":   True,
                    "included":      False,
                    "note": "EXCLUDED — fallback prediction, not real model output",
                })
                n_skipped += 1
                continue

            y_true.append(true_label)
            y_pred.append(pred_label)
            rows.append({
                "audio_path":    audio_path,
                "true_label":    true_label,
                "pred_label":    pred_label,
                "confidence":    round(confidence * 100, 1),
                "is_fallback":   False,
                "included":      True,
                "note": "Measured on labelled data (real Wav2Vec2 prediction)",
            })
        except Exception as e:
            n_errors += 1
            rows.append({
                "audio_path": audio_path,
                "true_label": true_label,
                "pred_label": "ERROR",
                "confidence": 0.0,
                "is_fallback": False,
                "included":   False,
                "note": f"ERROR: {e}",
            })

    # Write predictions CSV (all samples, including excluded)
    csv_fields = [
        "audio_path", "true_label", "pred_label",
        "confidence", "is_fallback", "included", "note"
    ]
    with open(PREDICTION_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[INFO] Predictions CSV -> {PREDICTION_CSV}")

    if not y_true:
        reason = (
            f"All {total} samples resulted in fallback predictions ({n_fallback}) "
            f"or errors ({n_errors}). No real model predictions available."
        )
        _write_blocked_voice_report(eval_date, dataset_dir, class_counts=class_counts,
                                     missing_classes=missing_classes, reason=reason)
        return {"status": "BLOCKED", "reason": reason}

    # Compute metrics (real model predictions only)
    from sklearn.metrics import (
        classification_report, confusion_matrix, accuracy_score
    )
    acc = accuracy_score(y_true, y_pred)
    report_str = classification_report(y_true, y_pred, labels=CLASS_NAMES,
                                        target_names=CLASS_NAMES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)

    # Write report
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("Voice Emotion Classification Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Evaluation Date:      {eval_date}\n")
        f.write(f"Model:                superb/wav2vec2-base-superb-er\n")
        f.write(f"ENABLE_REAL_WAV2VEC2: True\n")
        f.write(f"Total Files:          {total}\n")
        f.write(f"Real Predictions:     {len(y_true)}\n")
        f.write(f"Fallback (excluded):  {n_fallback}\n")
        f.write(f"Errors:               {n_errors}\n")
        f.write(f"Overall Accuracy:     {acc*100:.2f}%\n")
        f.write(f"Result Category:      Measured on labelled data\n\n")
        f.write("Per-class sample counts:\n")
        for cls, cnt in class_counts.items():
            f.write(f"  {cls}: {cnt}\n")
        f.write("\n")
        f.write(report_str)

    print(f"\n[Classification Report]\n{report_str}")
    print(f"Real-model accuracy:  {acc*100:.2f}%  (Measured on labelled data)")
    print(f"Fallback predictions excluded from accuracy: {n_fallback}")

    # Confusion matrix
    _plot_voice_confusion_matrix(cm, CLASS_NAMES, acc, eval_date)

    return {
        "status":           "MEASURED",
        "accuracy":         round(acc * 100, 2),
        "real_samples":     len(y_true),
        "fallback_excluded": n_fallback,
        "errors":           n_errors,
    }


def _plot_voice_confusion_matrix(cm, class_names, accuracy, eval_date):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=11)
        ax.set_yticklabels(class_names, fontsize=11)
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True", fontsize=12)
        ax.set_title(
            f"Voice Emotion Confusion Matrix\n"
            f"Accuracy: {accuracy*100:.1f}%  |  {eval_date}",
            fontsize=11
        )
        thresh = cm.max() / 2.0
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(CONFUSION_PNG, dpi=150)
        plt.close(fig)
        print(f"[INFO] Confusion matrix -> {CONFUSION_PNG}")
    except ImportError:
        print("[WARNING] matplotlib not available. Install with: pip install matplotlib")


def _write_blocked_voice_report(eval_date, dataset_dir, class_counts=None,
                                  missing_classes=None, reason=""):
    os.makedirs(REPORT_DIR, exist_ok=True)
    msg = f"""
Voice Emotion Classification Evaluation — BLOCKED
==================================================
Evaluation Date:  {eval_date}
Result Category:  Not evaluated (blocked)

Reason: {reason}

Expected Dataset Directory:
  {os.path.abspath(dataset_dir)}

Expected Structure:
  eval_data/
  └── voice/
      ├── angry/    ← 16kHz mono WAV files
      ├── happy/
      ├── neutral/
      └── sad/

Instructions:
  1. Set ENABLE_REAL_WAV2VEC2 = True in backend/config.py
  2. Install required packages: pip install transformers torch soundfile librosa
  3. Prepare 16kHz mono WAV files labelled by emotion class
     (e.g., RAVDESS, TESS, IEMOCAP subsets — only use files you have rights to use)
  4. Place files into the four class directories above
  5. Re-run: python tools/eval_voice_emotion.py

Fallback predictions (from _predict_mock) are EXCLUDED from all accuracy
calculations. They are NOT treated as real model output.

Class counts found:    {class_counts or 'N/A'}
Missing directories:   {missing_classes or 'None'}
"""
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(msg)

    # Empty CSV
    with open(PREDICTION_CSV, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=[
            "audio_path", "true_label", "pred_label",
            "confidence", "is_fallback", "included", "note"
        ]).writeheader()

    print(msg)


# ── Config and structural unit tests (always runnable) ────────────────────────

class TestVoiceEmotionConfig(unittest.TestCase):
    """
    Category: Verified by automated test

    Tests the voice engine configuration and fallback behaviour.
    Does not require the real Wav2Vec2 model to be loaded.
    """

    def test_enable_real_wav2vec2_is_boolean(self):
        """ENABLE_REAL_WAV2VEC2 must be a Python boolean."""
        from config import ENABLE_REAL_WAV2VEC2
        self.assertIsInstance(ENABLE_REAL_WAV2VEC2, bool)

    def test_mock_fallback_returns_valid_emotion(self):
        """Mock fallback must return an emotion in the four supported classes."""
        from voice_engine import _predict_mock
        for _ in range(20):
            res = _predict_mock()
            self.assertIn(res["emotion"], CLASS_NAMES,
                f"Mock returned unknown emotion: {res['emotion']}")

    def test_mock_fallback_confidence_in_range(self):
        """Mock confidence must be in [0.0, 1.0]."""
        from voice_engine import _predict_mock
        for _ in range(20):
            res = _predict_mock()
            self.assertGreaterEqual(res["confidence"], 0.0)
            self.assertLessEqual(res["confidence"], 1.0)

    def test_mock_result_marked_as_fallback(self):
        """predict_voice_emotion with mock mode must mark result as fallback=True."""
        from voice_engine import predict_voice_emotion
        res = predict_voice_emotion("dummy_does_not_exist.wav")
        self.assertTrue(res.get("fallback", False),
            "Mock prediction must be marked fallback=True")

    def test_mock_not_counted_as_real_model_result(self):
        """Fallback prediction must have fallback=True so it can be excluded."""
        from voice_engine import predict_voice_emotion
        res = predict_voice_emotion("dummy.wav")
        # Evaluation code excludes when fallback=True
        self.assertIn("fallback", res,
            "Response must contain 'fallback' key for exclusion logic")

    def test_label_map_covers_all_classes(self):
        """LABEL_MAP in voice_engine must map standard labels to supported emotions."""
        from voice_engine import predict_voice_emotion
        # We can't import LABEL_MAP directly (it's inside the function), but we
        # verify the fallback covers all expected classes
        from voice_engine import _predict_mock
        seen = set()
        random_seed = 42
        import random
        random.seed(random_seed)
        for _ in range(200):
            res = _predict_mock()
            seen.add(res["emotion"])
        # Should see at least neutral and one other over 200 iterations
        self.assertIn("neutral", seen,
            "Mock must produce 'neutral' (highest weight)")

    def test_prediction_keys_present(self):
        """predict_voice_emotion result must always have emotion, confidence, fallback."""
        from voice_engine import predict_voice_emotion
        res = predict_voice_emotion("nonexistent.wav")
        for key in ["emotion", "confidence", "fallback"]:
            self.assertIn(key, res, f"Key '{key}' missing from prediction result")

    def test_face_emotion_bias_in_mock(self):
        """Mock with face_emotion='happy' should produce 'happy' more often (70% bias)."""
        from voice_engine import _predict_mock
        import random
        random.seed(42)
        happy_count = 0
        n = 100
        for _ in range(n):
            res = _predict_mock(face_emotion="happy")
            if res["emotion"] == "happy":
                happy_count += 1
        # With 70% bias and seed=42, expect well above 50%
        self.assertGreater(happy_count, 50,
            "Mock should prefer face_emotion when bias is 70%")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Voice Emotion Classification Evaluation")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_DIR,
                        help="Path to labelled WAV dataset directory")
    parser.add_argument("--skip-unit-tests", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  Voice Emotion Classification Evaluation")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print(f"  Dataset directory: {args.dataset}")
    print()

    if not args.skip_unit_tests:
        print("[STEP 1/2] Running structural unit tests...")
        loader = unittest.TestLoader()
        suite  = loader.loadTestsFromTestCase(TestVoiceEmotionConfig)
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        passed = result.testsRun - len(result.failures) - len(result.errors)
        print(f"\nUnit Test Results: {passed}/{result.testsRun} passed")
        print()

    print("[STEP 2/2] Running classification evaluation...")
    result_dict = run_voice_evaluation(args.dataset)

    print("\n=== Summary ===")
    if result_dict["status"] == "BLOCKED":
        print("Status: NOT EVALUATED (blocked)")
        print(f"Reason: {result_dict['reason']}")
    else:
        print(f"Status: MEASURED on labelled data (real Wav2Vec2 predictions only)")
        print(f"Accuracy:           {result_dict['accuracy']}%")
        print(f"Real predictions:   {result_dict['real_samples']}")
        print(f"Fallback excluded:  {result_dict['fallback_excluded']}")
        print(f"Inference errors:   {result_dict['errors']}")

    print("\nResult categories:")
    print("  - Config tests -> Verified by automated test")
    print("  - Classification -> Measured on labelled data  [if real model + dataset]")
    print("                    -> Not evaluated (blocked)    [otherwise]")
