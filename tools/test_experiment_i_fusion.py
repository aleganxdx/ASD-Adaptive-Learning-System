import math
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import config
from multimodal import canonical_unavailable, fuse_canonical_emotions


def _obs(probs, quality=1.0, available=True, is_fallback=False, ts=None, model_id="test"):
    best = max(probs, key=probs.get)
    return {
        "probabilities": probs,
        "predicted_emotion": best if available else None,
        "confidence": probs[best] if available else 0.0,
        "available": available,
        "signal_quality": quality,
        "timestamp": time.time() if ts is None else ts,
        "model_id": model_id,
        "is_fallback": is_fallback,
    }


class TestExperimentIFusion(unittest.TestCase):
    def test_canonical_emotion_order_and_production_defaults(self):
        self.assertEqual(config.EMOTIONS, ["Angry", "Happy", "Neutral", "Sad"])
        self.assertTrue(config.ENABLE_EXPERIMENTAL_FUSION)
        self.assertEqual(config.FACIAL_MODEL_VARIANT, "f2")
        self.assertEqual(config.VOICE_MODEL_VARIANT, "h3")
        self.assertEqual(config.FUSION_MODE, "confidence_weighted")

    def test_probability_normalization_and_strategies(self):
        now = 1000.0
        face = _obs({"Angry": 0.1, "Happy": 0.7, "Neutral": 0.1, "Sad": 0.1}, quality=0.9, ts=now)
        voice = _obs({"Angry": 0.6, "Happy": 0.2, "Neutral": 0.1, "Sad": 0.1}, quality=0.8, ts=now)

        eq = fuse_canonical_emotions(face, voice, strategy="equal_weight", now_ts=now)
        self.assertTrue(eq["available"])
        self.assertAlmostEqual(sum(eq["probabilities"].values()), 1.0, places=6)
        self.assertEqual(eq["predicted_emotion"], "Happy")

        cw = fuse_canonical_emotions(face, voice, strategy="confidence_weighted", now_ts=now)
        self.assertEqual(cw["predicted_emotion"], "Happy")
        self.assertGreater(cw["weights"]["face"], cw["weights"]["voice"])

        qr = fuse_canonical_emotions(
            face, voice, strategy="quality_reliability",
            reliability_weights={"face": 0.5, "voice": 1.0}, now_ts=now,
        )
        self.assertTrue(qr["available"])
        self.assertGreater(qr["weights"]["voice"], qr["weights"]["face"])

        st = fuse_canonical_emotions(face, voice, strategy="static_weighted", static_face_weight=0.1, now_ts=now)
        self.assertEqual(st["predicted_emotion"], "Angry")

    def test_missing_modalities_and_both_unavailable(self):
        now = 1000.0
        face = _obs({"Angry": 0.05, "Happy": 0.80, "Neutral": 0.10, "Sad": 0.05}, ts=now)
        voice = _obs({"Angry": 0.10, "Happy": 0.10, "Neutral": 0.10, "Sad": 0.70}, ts=now)
        unavail = canonical_unavailable(timestamp=now)

        only_f = fuse_canonical_emotions(face, unavail, strategy="quality_reliability", now_ts=now)
        self.assertTrue(only_f["available"])
        self.assertEqual(only_f["predicted_emotion"], "Happy")

        only_v = fuse_canonical_emotions(unavail, voice, strategy="quality_reliability", now_ts=now)
        self.assertTrue(only_v["available"])
        self.assertEqual(only_v["predicted_emotion"], "Sad")

        both_bad = fuse_canonical_emotions(unavail, unavail, strategy="quality_reliability", now_ts=now)
        self.assertFalse(both_bad["available"])
        self.assertIsNone(both_bad["predicted_emotion"])

    def test_stale_invalid_nan_and_zero_weights(self):
        now = 1000.0
        stale_face = _obs({"Angry": 0.8, "Happy": 0.1, "Neutral": 0.05, "Sad": 0.05}, ts=now - 60.0)
        fresh_voice = _obs({"Angry": 0.1, "Happy": 0.7, "Neutral": 0.1, "Sad": 0.1}, ts=now)

        res = fuse_canonical_emotions(stale_face, fresh_voice, max_age_sec=15.0, now_ts=now)
        self.assertTrue(res["available"])
        self.assertEqual(res["predicted_emotion"], "Happy")

        nan_obs = _obs({"Angry": math.nan, "Happy": 0.5, "Neutral": 0.3, "Sad": 0.2}, ts=now)
        res_nan = fuse_canonical_emotions(nan_obs, fresh_voice, now_ts=now)
        self.assertEqual(res_nan["predicted_emotion"], "Happy")

        zero_q_face = _obs({"Angry": 0.8, "Happy": 0.1, "Neutral": 0.05, "Sad": 0.05}, quality=0.0, ts=now)
        zero_q_voice = _obs({"Angry": 0.1, "Happy": 0.7, "Neutral": 0.1, "Sad": 0.1}, quality=0.0, ts=now)
        res_zero = fuse_canonical_emotions(zero_q_face, zero_q_voice, strategy="quality_reliability", now_ts=now)
        self.assertFalse(res_zero["available"])
        self.assertIsNone(res_zero["predicted_emotion"])

    def test_fallback_rejected_as_unavailable(self):
        now = 1000.0
        fb = _obs({"Angry": 0.1, "Happy": 0.1, "Neutral": 0.7, "Sad": 0.1}, is_fallback=True, ts=now)
        res = fuse_canonical_emotions(fb, None, now_ts=now)
        self.assertFalse(res["available"])
        self.assertIsNone(res["predicted_emotion"])

    def test_voice_explicit_bad_checkpoint_not_fabricated(self):
        import voice_engine
        old_val = config.VOICE_MODEL_PATH
        try:
            config.VOICE_MODEL_PATH = "D:/nonexistent_model_dir_experiment_i"
            voice_engine.reset_voice_cache()
            res = voice_engine.predict_voice_emotion_canonical("nonexistent.wav")
            self.assertFalse(res["available"])
            self.assertIsNone(res["predicted_emotion"])
        finally:
            config.VOICE_MODEL_PATH = old_val
            voice_engine.reset_voice_cache()

    def test_real_h3_voice_and_flask_experimental_session_isolation(self):
        import io
        import json
        import cv2
        import voice_engine
        from emotion_engine import predict_emotion_canonical
        from app import app, db

        h3_dir = os.path.join(os.path.dirname(__file__), "..", "model", "experiment_h", "h3_wav2vec2_joint_crema_ravdess")
        sample_wav = os.path.join(os.path.dirname(__file__), "..", "dataset", "voice_raw", "CREMA-D", "AudioWAV", "1074_DFA_ANG_XX.wav")
        sample_vid = os.path.join(os.path.dirname(__file__), "..", "dataset", "voice_raw", "CREMA-D", "VideoFlash", "1074_DFA_ANG_XX.flv")
        if not (os.path.isdir(h3_dir) and os.path.exists(sample_wav) and os.path.exists(sample_vid)):
            self.skipTest("Real H3 checkpoint or sample CREMA-D clip not present")

        cap = cv2.VideoCapture(sample_vid)
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)
        face_res = predict_emotion_canonical(frame, signal_quality=0.9)
        self.assertTrue(face_res["available"])
        self.assertAlmostEqual(sum(face_res["probabilities"].values()), 1.0, places=5)

        old_vpath = config.VOICE_MODEL_PATH
        old_flag = config.ENABLE_EXPERIMENTAL_FUSION
        try:
            config.VOICE_MODEL_PATH = h3_dir
            config.ENABLE_EXPERIMENTAL_FUSION = True
            voice_engine.reset_voice_cache()
            v_res = voice_engine.predict_voice_emotion_canonical(sample_wav)
            self.assertTrue(v_res["available"])
            self.assertFalse(v_res["is_fallback"])
            self.assertEqual(v_res["predicted_emotion"], "Angry")
            self.assertAlmostEqual(sum(v_res["probabilities"].values()), 1.0, places=5)

            if not getattr(app, "_test_db_initialized", False):
                from sqlalchemy.pool import StaticPool
                app.config["TESTING"] = True
                app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
                app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"connect_args": {"check_same_thread": False}, "poolclass": StaticPool}
                app.extensions.pop("sqlalchemy", None)
                db.init_app(app)
                app._test_db_initialized = True

            with app.app_context():
                db.create_all()
                client = app.test_client()
                for cid in ("CHILD_A", "CHILD_B"):
                    with client.session_transaction() as sess:
                        sess["user_id"] = 1
                        sess["child_id"] = cid
                        sess["username"] = cid
                        sess["role"] = "child"
                    with open(sample_wav, "rb") as wf:
                        resp = client.post(
                            "/api/voice-emotion",
                            data={"audio": (io.BytesIO(wf.read()), "1074_DFA_ANG_XX.wav")},
                            content_type="multipart/form-data",
                        )
                    self.assertEqual(resp.status_code, 200)
                    payload = json.loads(resp.data.decode("utf-8"))
                    self.assertTrue(payload["success"])
                    self.assertFalse(payload["fallback"])
        finally:
            config.VOICE_MODEL_PATH = old_vpath
            config.ENABLE_EXPERIMENTAL_FUSION = old_flag
            voice_engine.reset_voice_cache()


if __name__ == "__main__":
    unittest.main()
