import unittest
import os
import sys
import json
import io

# Ensure backend is in python path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "backend"))

from app import app, db
from auth import EmotionLog
from voice_engine import predict_voice_emotion

class TestVoiceEmotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not getattr(app, "_test_db_initialized", False):
            from sqlalchemy.pool import StaticPool
            app.config["TESTING"] = True
            app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
            app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
                "connect_args": {"check_same_thread": False},
                "poolclass": StaticPool,
            }
            app.extensions.pop("sqlalchemy", None)
            db.init_app(app)
            app._test_db_initialized = True

    def setUp(self):
        self.app = app.test_client()
        self.app_context = app.app_context()
        self.app_context.push()

        # Drop + recreate tables for a clean test environment
        db.drop_all()
        db.create_all()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def test_voice_engine_mock_fallback(self):
        """Test mock voice emotion classifier fallback."""
        res = predict_voice_emotion("dummy_path.wav", face_emotion="Happy")
        self.assertIn("emotion", res)
        self.assertIn("confidence", res)
        self.assertIn(res["emotion"], ["happy", "neutral", "sad", "angry"])

    def test_emotion_fusion_rules(self):
        """Test the confidence-weighted fusion rules via mock objects."""
        # Test Case 1: Same emotions
        # Face = Happy, Voice = Happy -> Fused = Happy
        self.assertEqual(self.fuse_helper("Happy", 0.90, "Happy", 0.80), "Happy")
        
        # Test Case 2: One is neutral
        # Face = Happy, Voice = Neutral -> Fused = Happy
        self.assertEqual(self.fuse_helper("Happy", 0.60, "Neutral", 0.90), "Happy")
        self.assertEqual(self.fuse_helper("Neutral", 0.70, "Sad", 0.80), "Sad")
        
        # Test Case 3: Conflicting active emotions
        # Face = Happy (0.80), Voice = Sad (0.60) -> Fused = Happy (confidence weighted)
        self.assertEqual(self.fuse_helper("Happy", 0.80, "Sad", 0.60), "Happy")

        # Face = Happy (0.50), Voice = Sad (0.70) -> Fused = Sad (confidence weighted)
        self.assertEqual(self.fuse_helper("Happy", 0.50, "Sad", 0.70), "Sad")

    def test_api_endpoint_and_logging(self):
        """Test `/api/voice-emotion` endpoint and DB logging."""
        with self.app as c:
            with c.session_transaction() as sess:
                sess["user_id"] = 1
                sess["child_id"] = "ASD001"
                sess["username"] = "child1"
                sess["role"] = "child"
                
            # Create a simple valid 44-byte WAV header in memory
            wav_data = bytearray(44)
            wav_data[0:4] = b"RIFF"
            wav_data[8:12] = b"WAVE"
            wav_data[12:16] = b"fmt "
            wav_data[16:20] = (16).to_bytes(4, "little")
            wav_data[20:22] = (1).to_bytes(2, "little")
            wav_data[22:24] = (1).to_bytes(2, "little")
            wav_data[24:28] = (16000).to_bytes(4, "little")
            wav_data[28:32] = (32000).to_bytes(4, "little")
            wav_data[32:34] = (2).to_bytes(2, "little")
            wav_data[34:36] = (16).to_bytes(2, "little")
            wav_data[36:40] = b"data"
            wav_data[40:44] = (0).to_bytes(4, "little")
            
            response = c.post(
                "/api/voice-emotion",
                data={"audio": (io.BytesIO(wav_data), "voice.wav")},
                content_type="multipart/form-data"
            )
            self.assertEqual(response.status_code, 200)
            data = json.loads(response.data.decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertIn("voice_emotion", data)
            self.assertIn("fused_emotion", data)
            
            # Verify database entry exists
            log = EmotionLog.query.filter_by(child_id="ASD001").order_by(EmotionLog.id.desc()).first()
            self.assertIsNotNone(log)
            self.assertEqual(log.child_id, "ASD001")

            # Verify empty audio is rejected gracefully with 400
            empty_resp = c.post(
                "/api/voice-emotion",
                data={"audio": (io.BytesIO(b""), "empty.wav")},
                content_type="multipart/form-data"
            )
            self.assertEqual(empty_resp.status_code, 400)
            empty_data = json.loads(empty_resp.data.decode("utf-8"))
            self.assertFalse(empty_data["success"])

    def fuse_helper(self, face_emo, face_conf, voice_emo, voice_conf):
        """Fusion logic replication helper."""
        f_emo = face_emo.capitalize() if face_emo else "Neutral"
        v_emo = voice_emo.capitalize() if voice_emo else "Neutral"
        
        if f_emo == v_emo:
            return f_emo
        elif f_emo == "Neutral":
            return v_emo
        elif v_emo == "Neutral":
            return f_emo
        else:
            return f_emo if face_conf >= voice_conf else v_emo

if __name__ == "__main__":
    unittest.main()
