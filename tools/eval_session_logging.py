"""
eval_session_logging.py — Session Logging & Data Integrity Evaluation
======================================================================
Category: Verified by automated test

Verifies:
  1. Session start and stop times are recorded correctly
  2. Answers and evaluation results are persisted
  3. Emotion logs are stored with the correct child_id
  4. Mastery and attempt events are associated with the correct student and session
  5. Polling /get_state does not create duplicate records
  6. Session summaries contain accumulated data (questions_answered, accuracy, etc.)
  7. CSV exports contain expected records and valid timestamps
  8. DB records and CSV exports are consistent for the same session
  9. Missing / failed observations are handled explicitly (not silently fabricated)

Uses an isolated in-memory SQLite database.
Production users.db is never touched.

Run:
    python tools/eval_session_logging.py

Or via pytest:
    pytest tools/eval_session_logging.py -v
"""

import os
import sys
import csv
import io
import json
import unittest
from datetime import datetime, timezone
from sqlalchemy.pool import StaticPool

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app import app, db, state as shared_state, _lock
from auth import run_migrations, LearningSession, EmotionLog, ChildProfile
from question_engine import (
    seed_questions, Question, QuestionAttempt, ChildMastery,
)

REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "eval_reports")


# ── Base test class ───────────────────────────────────────────────────────────

class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not getattr(app, "_test_db_initialized", False):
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
        self.ctx = app.app_context()
        self.ctx.push()
        db.drop_all()
        db.create_all()
        run_migrations(db)
        seed_questions(db)
        self.client = app.test_client()

        # Register & login a child
        resp = self.client.post("/register", json={
            "username": "session_child", "password": "password123",
            "role": "child", "child_name": "Session Test Child",
            "age": 9, "sensory_sensitivity": "Low",
            "preferred_modality": "Visual",
        })
        data = json.loads(resp.data)
        self.child_id = data.get("child_id")
        self.client.post("/login", json={
            "username": "session_child", "password": "password123"
        })

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.ctx.pop()


# ── 1. Session start/stop times ───────────────────────────────────────────────

class TestSessionTiming(_Base):

    def test_start_camera_sets_running_true(self):
        """start_camera sets camera_running = True in shared state."""
        resp = self.client.get("/start_camera")
        self.assertEqual(resp.status_code, 200)
        with _lock:
            self.assertTrue(shared_state["camera_running"])

    def test_stop_camera_saves_learning_session(self):
        """stop_camera persists a LearningSession row with correct child_id."""
        self.client.get("/start_camera")
        self.client.get("/stop_camera")
        sessions = LearningSession.query.filter_by(child_id=self.child_id).all()
        self.assertGreaterEqual(len(sessions), 1,
            "At least one LearningSession must be saved on stop")

    def test_session_date_is_not_null(self):
        """LearningSession.session_date must be populated (not None)."""
        self.client.get("/start_camera")
        self.client.get("/stop_camera")
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(s)
        self.assertIsNotNone(s.session_date, "session_date must not be None")

    def test_session_duration_recorded(self):
        """Duration field in LearningSession must be present (>= 0)."""
        self.client.get("/start_camera")
        self.client.get("/stop_camera")
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(s)
        self.assertGreaterEqual(s.duration, 0, "duration must be non-negative")

    def test_session_date_is_valid_datetime(self):
        """session_date must be a valid datetime object (parseable to ISO)."""
        self.client.get("/start_camera")
        self.client.get("/stop_camera")
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(s)
        d = s.to_dict()
        # Must parse without raising
        parsed = datetime.fromisoformat(d["session_date"])
        self.assertIsInstance(parsed, datetime)


# ── 2. Answer persistence ─────────────────────────────────────────────────────

class TestAnswerPersistence(_Base):

    def test_correct_answer_stored_in_db(self):
        """Correct submit creates a QuestionAttempt with is_correct=True."""
        self.client.get("/start_camera")
        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id = q_data["question_id"]
        q_entity = db.session.get(Question, q_id)

        self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": q_entity.correct_answer,
            "response_time_ms": 4000,
        })
        attempt = QuestionAttempt.query.filter_by(
            child_id=self.child_id, question_id=q_id).first()
        self.assertIsNotNone(attempt)
        self.assertTrue(attempt.is_correct)

    def test_incorrect_answer_stored_in_db(self):
        """Incorrect submit creates a QuestionAttempt with is_correct=False."""
        self.client.get("/start_camera")
        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id   = q_data["question_id"]

        self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": "DEFINITELY_WRONG",
            "response_time_ms": 4000,
        })
        attempt = QuestionAttempt.query.filter_by(
            child_id=self.child_id, question_id=q_id).first()
        self.assertIsNotNone(attempt)
        self.assertFalse(attempt.is_correct)

    def test_reward_stored_for_attempt(self):
        """Reward value must be stored (>= 0) in QuestionAttempt."""
        self.client.get("/start_camera")
        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id   = q_data["question_id"]
        q_entity = db.session.get(Question, q_id)

        self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": q_entity.correct_answer,
            "response_time_ms": 3000,
        })
        attempt = QuestionAttempt.query.filter_by(
            child_id=self.child_id, question_id=q_id).first()
        self.assertGreaterEqual(attempt.reward, 0.0)

    def test_attempt_associated_with_correct_child(self):
        """Attempt must be linked to the logged-in child's ID."""
        self.client.get("/start_camera")
        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id   = q_data["question_id"]
        q_entity = db.session.get(Question, q_id)

        self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": q_entity.correct_answer,
            "response_time_ms": 3000,
        })
        attempt = QuestionAttempt.query.filter_by(question_id=q_id).first()
        self.assertEqual(attempt.child_id, self.child_id,
            "Attempt must be linked to the correct child_id")


# ── 3. Emotion log storage ────────────────────────────────────────────────────

class TestEmotionLogStorage(_Base):

    def _post_valid_audio(self):
        wav_data = bytearray(44)
        wav_data[0:4]   = b"RIFF"
        wav_data[8:12]  = b"WAVE"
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
        return self.client.post(
            "/api/voice-emotion",
            data={"audio": (io.BytesIO(wav_data), "voice.wav")},
            content_type="multipart/form-data",
        )

    def test_emotion_log_created_on_voice_endpoint(self):
        """POSTing valid audio to /api/voice-emotion must create an EmotionLog row."""
        resp = self._post_valid_audio()
        self.assertEqual(resp.status_code, 200)
        log = EmotionLog.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(log, "EmotionLog must be created after voice endpoint call")

    def test_emotion_log_has_valid_child_id(self):
        """EmotionLog row must have the correct child_id."""
        self._post_valid_audio()
        log = EmotionLog.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(log)
        self.assertEqual(log.child_id, self.child_id)

    def test_empty_audio_rejected_not_silently_logged(self):
        """Empty audio must be rejected (400) — not silently stored as valid."""
        resp = self.client.post(
            "/api/voice-emotion",
            data={"audio": (io.BytesIO(b""), "empty.wav")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400,
            "Empty audio must be explicitly rejected with 400, not silently fabricated")
        data = json.loads(resp.data)
        self.assertFalse(data["success"])

    def test_no_audio_file_rejected(self):
        """Request without audio file must return 400."""
        resp = self.client.post("/api/voice-emotion", data={},
                                content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 400)


# ── 4. Mastery correctness per student ───────────────────────────────────────

class TestMasteryAssociation(_Base):

    def test_mastery_associated_with_correct_child(self):
        """ChildMastery rows must be linked only to the submitting child."""
        self.client.get("/start_camera")
        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id   = q_data["question_id"]
        q_entity = db.session.get(Question, q_id)

        self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": q_entity.correct_answer,
            "response_time_ms": 3000,
        })
        mastery_rows = ChildMastery.query.filter_by(child_id=self.child_id).all()
        self.assertGreaterEqual(len(mastery_rows), 1,
            "At least one ChildMastery row must exist for the child after submit")
        for m in mastery_rows:
            self.assertEqual(m.child_id, self.child_id,
                "ChildMastery row must have the correct child_id")


# ── 5. No duplicate records from polling ─────────────────────────────────────

class TestNoDuplicatesOnPolling(_Base):

    def test_polling_get_state_does_not_create_db_records(self):
        """Calling /get_state repeatedly must not create any DB records."""
        self.client.get("/start_camera")
        initial_attempts = QuestionAttempt.query.count()
        initial_sessions = LearningSession.query.count()
        initial_logs     = EmotionLog.query.count()

        for _ in range(10):
            self.client.get("/get_state")

        self.assertEqual(QuestionAttempt.query.count(), initial_attempts,
            "Polling /get_state must not create QuestionAttempt records")
        self.assertEqual(LearningSession.query.count(), initial_sessions,
            "Polling /get_state must not create LearningSession records")
        self.assertEqual(EmotionLog.query.count(), initial_logs,
            "Polling /get_state must not create EmotionLog records")


# ── 6. Session summary accuracy ───────────────────────────────────────────────

class TestSessionSummaryAccuracy(_Base):

    def test_session_summary_reflects_answered_questions(self):
        """LearningSession.questions_answered must count real submitted attempts."""
        self.client.get("/start_camera")
        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id   = q_data["question_id"]
        q_entity = db.session.get(Question, q_id)

        self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": q_entity.correct_answer,
            "response_time_ms": 3000,
        })
        self.client.get("/stop_camera")
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(s)
        self.assertEqual(s.questions_answered, 1,
            "questions_answered must reflect actual submitted attempts")

    def test_session_accuracy_calculation_correct(self):
        """accuracy = (correct / total) * 100 must match the actual answers."""
        self.client.get("/start_camera")
        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id   = q_data["question_id"]
        q_entity = db.session.get(Question, q_id)

        # Submit correct answer
        self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": q_entity.correct_answer,
            "response_time_ms": 3000,
        })
        self.client.get("/stop_camera")
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(s)
        self.assertEqual(s.correct_answers, 1)
        self.assertAlmostEqual(s.accuracy, 100.0, places=1)

    def test_session_summary_zero_answers_handled(self):
        """A session with no answered questions must not error on accuracy."""
        self.client.get("/start_camera")
        self.client.get("/stop_camera")
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(s)
        self.assertEqual(s.questions_answered, 0)
        self.assertIsNotNone(s.accuracy)  # Should be 0.0, not None/error


# ── 7 & 8. CSV export consistency ────────────────────────────────────────────

class TestCSVExportConsistency(_Base):
    """
    Verifies that CSV exports of session data match DB records.
    The system doesn't have a dedicated CSV export endpoint, so we test
    the to_dict() serialization for CSV compatibility (which the teacher
    dashboard uses) and validate timestamp and data integrity.
    """

    def _make_session_row(self):
        """Create one real session and return DB record + dict."""
        self.client.get("/start_camera")
        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id   = q_data["question_id"]
        q_entity = db.session.get(Question, q_id)
        self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": q_entity.correct_answer,
            "response_time_ms": 3000,
        })
        self.client.get("/stop_camera")
        return LearningSession.query.filter_by(child_id=self.child_id).first()

    def test_session_to_dict_all_required_fields_present(self):
        """to_dict() for LearningSession must include all expected keys."""
        s = self._make_session_row()
        d = s.to_dict()
        required_keys = [
            "id", "child_id", "session_date", "duration",
            "questions_answered", "correct_answers", "accuracy",
            "dominant_emotion", "average_attention", "overall_mastery",
        ]
        for key in required_keys:
            self.assertIn(key, d, f"Missing key '{key}' in session to_dict()")

    def test_session_date_iso_format_parseable(self):
        """session_date in to_dict() must be a valid ISO 8601 string."""
        s = self._make_session_row()
        d = s.to_dict()
        date_str = d.get("session_date")
        self.assertIsNotNone(date_str)
        parsed = datetime.fromisoformat(date_str)
        self.assertIsInstance(parsed, datetime)

    def test_csv_written_row_count_matches_db(self):
        """
        Write sessions to CSV and verify row count matches DB query count.
        Simulates what a CSV export function would do.
        """
        self._make_session_row()
        sessions_in_db = LearningSession.query.filter_by(child_id=self.child_id).all()
        n_db = len(sessions_in_db)

        # Simulate CSV export
        output = io.StringIO()
        fieldnames = [
            "id", "child_id", "session_date", "duration",
            "questions_answered", "correct_answers", "accuracy",
            "dominant_emotion", "average_attention", "overall_mastery",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for s in sessions_in_db:
            writer.writerow(s.to_dict())

        output.seek(0)
        reader = csv.DictReader(output)
        csv_rows = list(reader)
        self.assertEqual(len(csv_rows), n_db,
            "CSV row count must match DB session count")

    def test_csv_accuracy_matches_db_accuracy(self):
        """Accuracy value in CSV must match the DB record exactly."""
        self._make_session_row()
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        db_accuracy = s.accuracy

        d = s.to_dict()
        self.assertAlmostEqual(d["accuracy"], db_accuracy, places=1,
            msg="CSV accuracy must match DB accuracy")

    def test_attempt_export_row_count_matches_db(self):
        """QuestionAttempt export row count must match DB for this child."""
        self.client.get("/start_camera")
        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id   = q_data["question_id"]
        q_entity = db.session.get(Question, q_id)
        self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": q_entity.correct_answer,
            "response_time_ms": 3000,
        })

        attempts_in_db = QuestionAttempt.query.filter_by(child_id=self.child_id).all()
        n_db = len(attempts_in_db)
        self.assertEqual(n_db, 1, "Must have exactly 1 attempt in DB")

        # Simulate CSV
        output = io.StringIO()
        fieldnames = [
            "attempt_id", "child_id", "question_id",
            "selected_answer", "is_correct", "response_time", "reward", "timestamp"
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for a in attempts_in_db:
            writer.writerow({
                "attempt_id":      a.attempt_id,
                "child_id":        a.child_id,
                "question_id":     a.question_id,
                "selected_answer": a.selected_answer,
                "is_correct":      a.is_correct,
                "response_time":   a.response_time,
                "reward":          a.reward,
                "timestamp":       a.timestamp.isoformat() if a.timestamp else "",
            })
        output.seek(0)
        reader = csv.DictReader(output)
        self.assertEqual(len(list(reader)), n_db)


# ── 9. Missing / failed observations handling ─────────────────────────────────

class TestMissingObservationHandling(_Base):

    def test_session_with_no_emotion_logs_still_saves(self):
        """A session with no emotion logs must still produce a LearningSession."""
        self.client.get("/start_camera")
        # No voice emotion calls → no EmotionLog rows
        self.client.get("/stop_camera")
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(s, "LearningSession must save even without emotion logs")

    def test_dominant_emotion_defaults_to_neutral_when_no_observations(self):
        """When no emotion observations: dominant_emotion defaults to 'Neutral'."""
        self.client.get("/start_camera")
        self.client.get("/stop_camera")
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(s)
        # The camera state defaults emotion_counts to all zeros → default 'Neutral'
        self.assertEqual(s.dominant_emotion, "Neutral",
            "dominant_emotion must default to Neutral when no observations")

    def test_average_attention_defaults_to_zero_when_no_observations(self):
        """When no attention observations: average_attention defaults to 0."""
        self.client.get("/start_camera")
        self.client.get("/stop_camera")
        s = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(s)
        self.assertEqual(s.average_attention, 0,
            "average_attention must default to 0 when no attention frames")

    def test_submit_unknown_question_returns_404(self):
        """Submitting an answer for a non-existent question must return 404."""
        self.client.get("/start_camera")
        resp = self.client.post("/api/question/submit", json={
            "question_id": "does_not_exist_q999",
            "selected_answer": "Blue",
            "response_time_ms": 2000,
        })
        self.assertEqual(resp.status_code, 404,
            "Unknown question must return 404, not fabricate a success")

    def test_submit_without_child_session_returns_400(self):
        """Submitting without being logged in as a child must return 400."""
        # Log out first
        self.client.get("/logout")
        resp = self.client.post("/api/question/submit", json={
            "question_id": "colours_easy_001",
            "selected_answer": "Red",
            "response_time_ms": 2000,
        })
        # Either 401 (login required) or 400 (no child profile)
        self.assertIn(resp.status_code, [400, 401],
            "Missing child session must return 400 or 401")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Session Logging & Data Integrity Evaluation")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print("\n[!] Using isolated in-memory database — production users.db is SAFE\n")

    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    for cls in [
        TestSessionTiming, TestAnswerPersistence,
        TestEmotionLogStorage, TestMasteryAssociation,
        TestNoDuplicatesOnPolling, TestSessionSummaryAccuracy,
        TestCSVExportConsistency, TestMissingObservationHandling,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    passed = result.testsRun - len(result.failures) - len(result.errors)
    print(f"\nTest Results: {passed}/{result.testsRun} passed "
          f"({'FAIL' if result.failures or result.errors else 'PASS'})")
    print("\nResult category: Verified by automated test")
    print("NOTE: Production database was not modified during this evaluation.")
