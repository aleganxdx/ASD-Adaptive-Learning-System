import io
import json
import os
import sys
import unittest
from sqlalchemy.pool import StaticPool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import config
from app import app, db
from auth import EmotionLog, LearningSession, run_migrations
from emotion_engine import predict_emotion_canonical
from multimodal import canonical_unavailable, fuse_canonical_emotions
from question_engine import ChildMastery, Question, QuestionAttempt, seed_questions
import voice_engine


class TestExperimentLProduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not getattr(app, "_test_db_initialized", False):
            app.config["TESTING"] = True
            app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
            app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"connect_args": {"check_same_thread": False}, "poolclass": StaticPool}
            app.extensions.pop("sqlalchemy", None)
            db.init_app(app)
            app._test_db_initialized = True

    def setUp(self):
        self.ctx = app.app_context()
        self.ctx.push()
        db.drop_all()
        db.create_all()
        run_migrations(db)
        seed_questions(db)
        self.client = app.test_client()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.ctx.pop()

    def test_promoted_checkpoints_and_config(self):
        cfg = config.get_active_production_config()
        self.assertEqual(cfg["facial_model_variant"], "f2")
        self.assertEqual(cfg["voice_model_variant"], "h3")
        self.assertEqual(cfg["fusion_mode"], "confidence_weighted")
        self.assertEqual(cfg["engagement_mode"], "canonical_non_penalizing")
        self.assertEqual(cfg["bandit_reward_mode"], "binary_correctness")
        self.assertEqual(cfg["adaptive_policy_mode"], "mastery_constrained_thompson")
        self.assertTrue(os.path.exists(cfg["facial_model_path"]))
        self.assertTrue(os.path.isdir(cfg["voice_model_path"]))
        self.assertTrue(os.path.exists(config.LEGACY_MODEL_PATH))

    def test_real_f2_h3_offline_and_cpu_recovery(self):
        import cv2
        sample_wav = os.path.join(os.path.dirname(__file__), "..", "dataset", "voice_raw", "CREMA-D", "AudioWAV", "1074_DFA_ANG_XX.wav")
        sample_vid = os.path.join(os.path.dirname(__file__), "..", "dataset", "voice_raw", "CREMA-D", "VideoFlash", "1074_DFA_ANG_XX.flv")
        if not (os.path.exists(sample_wav) and os.path.exists(sample_vid)):
            self.skipTest("CREMA-D sample files not present")

        cap = cv2.VideoCapture(sample_vid)
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)
        f_obs = predict_emotion_canonical(frame, signal_quality=0.9)
        self.assertTrue(f_obs["available"])
        self.assertEqual(list(f_obs["probabilities"].keys()), ["Angry", "Happy", "Neutral", "Sad"])

        old_dev = config.VOICE_DEVICE
        try:
            config.VOICE_DEVICE = "cpu"
            voice_engine.reset_voice_cache()
            v_obs = voice_engine.predict_voice_emotion_canonical(sample_wav)
            self.assertTrue(v_obs["available"])
            self.assertFalse(v_obs["is_fallback"])
            self.assertEqual(v_obs["predicted_emotion"], "Angry")
        finally:
            config.VOICE_DEVICE = old_dev
            voice_engine.reset_voice_cache()

        fused = fuse_canonical_emotions(f_obs, v_obs, strategy="confidence_weighted")
        self.assertTrue(fused["available"])
        self.assertAlmostEqual(sum(fused["probabilities"].values()), 1.0, places=5)

    def test_student_workflow_missing_hardware_and_persistence(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = 10
            sess["child_id"] = "L_STU_1"
            sess["username"] = "lstu1"
            sess["role"] = "child"

        # 1. Start session & get initial question (no webcam/mic needed)
        r_start = self.client.get("/start_camera")
        self.assertEqual(r_start.status_code, 200)
        r_q1 = self.client.get("/api/question/next")
        self.assertEqual(r_q1.status_code, 200)
        q1 = json.loads(r_q1.data.decode("utf-8"))

        # 2. Submit correct answer -> binary reward 1.0, BKT mastery updated
        r_sub = self.client.post(
            "/api/question/submit",
            json={"question_id": q1["question_id"], "selected_answer": q1["correct_answer"], "response_time_ms": 4000},
        )
        self.assertEqual(r_sub.status_code, 200)
        sub_data = json.loads(r_sub.data.decode("utf-8"))
        self.assertTrue(sub_data["is_correct"])
        attempt = QuestionAttempt.query.filter_by(child_id="L_STU_1").first()
        self.assertEqual(attempt.reward, 1.0)

        # 3. Get next question does not stall
        r_q2 = self.client.get(f"/api/question/next?current_question_id={q1['question_id']}")
        self.assertEqual(r_q2.status_code, 200)
        q2 = json.loads(r_q2.data.decode("utf-8"))
        self.assertNotEqual(q2["question_id"], q1["question_id"])

        # 4. Empty audio rejected gracefully (400)
        r_bad_aud = self.client.post("/api/voice-emotion", data={"audio": (io.BytesIO(b"bad"), "bad.wav")}, content_type="multipart/form-data")
        self.assertEqual(r_bad_aud.status_code, 400)

        # 5. Stop camera persists LearningSession
        r_stop = self.client.get("/stop_camera")
        self.assertEqual(r_stop.status_code, 200)
        ls = LearningSession.query.filter_by(child_id="L_STU_1").first()
        self.assertIsNotNone(ls)
        self.assertEqual(ls.questions_answered, 1)

    def test_unauthenticated_access_blocked(self):
        resp = self.client.get("/api/question/next")
        self.assertIn(resp.status_code, (302, 401))


if __name__ == "__main__":
    unittest.main()
