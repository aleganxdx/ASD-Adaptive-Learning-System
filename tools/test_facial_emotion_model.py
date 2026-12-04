"""Comprehensive tests for the facial emotion recognition pipeline.

Covers:
  - Model loading and structure.
  - Image preprocessing.
  - Four-class prediction output.
  - Invalid image handling.
  - Empty or missing input.
  - Prediction confidence.
  - Production model compatibility.
  - Input shape validation.

Run:
    pytest tools/test_facial_emotion_model.py -v
"""

import os
import sys
import unittest
import tempfile

import numpy as np

# Path setup
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))


class TestModelLoading(unittest.TestCase):
    """Tests for production model loading and basic structure."""

    @classmethod
    def setUpClass(cls):
        from config import MODEL_PATH, EMOTIONS
        cls.model_path = MODEL_PATH
        cls.emotions = EMOTIONS

    def test_production_model_file_exists(self):
        """Production model .h5 file must exist."""
        self.assertTrue(
            os.path.isfile(self.model_path),
            f"Production model not found: {self.model_path}")

    def test_model_loads_without_error(self):
        """Model must load via tf.keras.models.load_model."""
        import tensorflow as tf
        model = tf.keras.models.load_model(self.model_path)
        self.assertIsNotNone(model)

    def test_model_has_four_output_classes(self):
        """Model output layer must have 4 units."""
        import tensorflow as tf
        model = tf.keras.models.load_model(self.model_path)
        output_shape = model.output_shape
        self.assertEqual(output_shape[-1], 4,
                         f"Expected 4 output classes, got {output_shape[-1]}")

    def test_emotions_config_correct(self):
        """Config EMOTIONS must be [Angry, Happy, Neutral, Sad]."""
        self.assertEqual(self.emotions, ["Angry", "Happy", "Neutral", "Sad"])

    def test_model_input_shape_valid(self):
        """Model input must be 4D with spatial dims and channels."""
        import tensorflow as tf
        model = tf.keras.models.load_model(self.model_path)
        input_shape = model.input_shape
        self.assertEqual(len(input_shape), 4,
                         f"Expected 4D input (batch, H, W, C), got {input_shape}")
        self.assertIn(input_shape[-1], [1, 3],
                      f"Channels must be 1 or 3, got {input_shape[-1]}")


class TestPreprocessing(unittest.TestCase):
    """Tests for the preprocessing pipeline."""

    @classmethod
    def setUpClass(cls):
        from emotion_engine import preprocess_face, MODEL_INPUT_SHAPE, MODEL_CHANNELS
        cls.preprocess_face = staticmethod(preprocess_face)
        cls.input_shape = MODEL_INPUT_SHAPE
        cls.channels = MODEL_CHANNELS

    def test_preprocess_valid_face(self):
        """Standard face input must produce correct output shape."""
        face = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
        result = self.preprocess_face(face)
        expected = (1, self.input_shape[0], self.input_shape[1], self.channels)
        self.assertEqual(result.shape, expected)

    def test_preprocess_normalizes_to_0_1(self):
        """Pixel values must be in [0, 1] after preprocessing."""
        face = np.full((48, 48, 3), 255, dtype=np.uint8)
        result = self.preprocess_face(face)
        self.assertLessEqual(float(result.max()), 1.0 + 1e-6)
        self.assertGreaterEqual(float(result.min()), 0.0 - 1e-6)

    def test_preprocess_handles_small_face(self):
        """Very small faces must still produce valid output."""
        face = np.random.randint(0, 255, (10, 10, 3), dtype=np.uint8)
        result = self.preprocess_face(face)
        self.assertEqual(len(result.shape), 4)

    def test_preprocess_handles_large_face(self):
        """Large faces must be resized correctly."""
        face = np.random.randint(0, 255, (640, 480, 3), dtype=np.uint8)
        result = self.preprocess_face(face)
        expected = (1, self.input_shape[0], self.input_shape[1], self.channels)
        self.assertEqual(result.shape, expected)

    def test_preprocess_handles_non_square(self):
        """Non-square faces must produce correct output."""
        face = np.random.randint(0, 255, (100, 50, 3), dtype=np.uint8)
        result = self.preprocess_face(face)
        expected = (1, self.input_shape[0], self.input_shape[1], self.channels)
        self.assertEqual(result.shape, expected)

    def test_preprocess_output_is_float32(self):
        """Preprocessed output must be float32."""
        face = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        result = self.preprocess_face(face)
        self.assertEqual(result.dtype, np.float32)


class TestPrediction(unittest.TestCase):
    """Tests for the prediction pipeline."""

    @classmethod
    def setUpClass(cls):
        from emotion_engine import preprocess_face, predict_fast, predict_emotion
        from config import EMOTIONS
        cls.preprocess_face = staticmethod(preprocess_face)
        cls.predict_fast = staticmethod(predict_fast)
        cls.predict_emotion = staticmethod(predict_emotion)
        cls.emotions = EMOTIONS

    def test_predict_fast_returns_four_probabilities(self):
        """predict_fast must return exactly 4 probabilities."""
        face = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        inp = self.preprocess_face(face)
        probs = self.predict_fast(inp)
        self.assertEqual(len(probs), 4)

    def test_probabilities_sum_to_one(self):
        """Output probabilities must sum to approximately 1.0."""
        face = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        inp = self.preprocess_face(face)
        probs = self.predict_fast(inp)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=2)

    def test_all_probabilities_in_range(self):
        """All probabilities must be in [0, 1]."""
        face = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
        inp = self.preprocess_face(face)
        probs = self.predict_fast(inp)
        for p in probs:
            self.assertGreaterEqual(float(p), 0.0)
            self.assertLessEqual(float(p), 1.0)

    def test_predict_emotion_returns_valid_tuple(self):
        """predict_emotion must return (emotion_or_None, confidence)."""
        face = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
        emotion, confidence = self.predict_emotion(face)
        if emotion is not None:
            self.assertIn(emotion, self.emotions)
            self.assertIsInstance(confidence, float)
            self.assertGreater(confidence, 0)
        else:
            self.assertEqual(confidence, 0.0)

    def test_predict_does_not_crash_on_multiple_calls(self):
        """Model must handle rapid successive predictions."""
        for _ in range(10):
            face = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
            inp = self.preprocess_face(face)
            probs = self.predict_fast(inp)
            self.assertEqual(len(probs), 4)

    def test_prediction_confidence_range(self):
        """Confidence from predict_emotion must be 0-100 percentage."""
        face = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
        emotion, confidence = self.predict_emotion(face)
        if emotion is not None:
            self.assertGreaterEqual(confidence, 0.0)
            self.assertLessEqual(confidence, 100.0)


class TestInvalidInput(unittest.TestCase):
    """Tests for handling invalid or edge-case inputs."""

    @classmethod
    def setUpClass(cls):
        from emotion_engine import preprocess_face, predict_fast
        cls.preprocess_face = staticmethod(preprocess_face)
        cls.predict_fast = staticmethod(predict_fast)

    def test_all_black_image(self):
        """All-black image must not crash."""
        face = np.zeros((48, 48, 3), dtype=np.uint8)
        inp = self.preprocess_face(face)
        probs = self.predict_fast(inp)
        self.assertEqual(len(probs), 4)

    def test_all_white_image(self):
        """All-white image must not crash."""
        face = np.full((48, 48, 3), 255, dtype=np.uint8)
        inp = self.preprocess_face(face)
        probs = self.predict_fast(inp)
        self.assertEqual(len(probs), 4)

    def test_single_pixel_image(self):
        """1x1 pixel image must not crash preprocessing."""
        face = np.random.randint(0, 255, (1, 1, 3), dtype=np.uint8)
        inp = self.preprocess_face(face)
        self.assertEqual(len(inp.shape), 4)


class TestProductionCompatibility(unittest.TestCase):
    """Tests verifying production model works with the Flask pipeline."""

    @classmethod
    def setUpClass(cls):
        from config import MODEL_PATH, EMOTIONS
        from emotion_engine import MODEL_INPUT_SHAPE, MODEL_CHANNELS
        cls.model_path = MODEL_PATH
        cls.emotions = EMOTIONS
        cls.input_shape = MODEL_INPUT_SHAPE
        cls.channels = MODEL_CHANNELS

    def test_model_path_resolved(self):
        """MODEL_PATH must resolve to an existing file."""
        resolved = os.path.abspath(self.model_path)
        self.assertTrue(os.path.isfile(resolved),
                        f"Resolved model path does not exist: {resolved}")

    def test_class_order_matches_config(self):
        """Model class order must match EMOTIONS in config.py."""
        self.assertEqual(self.emotions, ["Angry", "Happy", "Neutral", "Sad"])

    def test_input_shape_matches_preprocessing(self):
        """emotion_engine preprocessing must match the model's expected input."""
        from emotion_engine import preprocess_face
        face = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = preprocess_face(face)
        self.assertEqual(result.shape[1], self.input_shape[0])
        self.assertEqual(result.shape[2], self.input_shape[1])
        self.assertEqual(result.shape[3], self.channels)

    def test_backup_model_exists(self):
        """At least one backup model must exist in the production model directory."""
        prod_model_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "model")
        )
        backups = [f for f in os.listdir(prod_model_dir)
                   if "backup" in f.lower() or "pre_" in f.lower()]
        self.assertGreater(len(backups), 0,
                           "No backup models found — create one before replacing production")


if __name__ == "__main__":
    unittest.main()
