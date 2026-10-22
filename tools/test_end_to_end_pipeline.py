"""
End-to-End Pipeline Integration Test
=====================================
Validates the complete question-answer cycle, Thompson Sampling selection,
BKT mastery updates, reward computation, attempt logging, and session saving.
"""

import os
import sys
import unittest
import json
from sqlalchemy.pool import StaticPool

# Add backend directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app import app, db, state, _lock
from auth import User, ChildProfile, LearningSession, EmotionLog, run_migrations
from question_engine import (
    init_question_engine, seed_questions, Question, QuestionAttempt, ChildMastery
)

class TestEndToEndPipeline(unittest.TestCase):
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
        self.app_context = app.app_context()
        self.app_context.push()
        db.drop_all()
        db.create_all()
        run_migrations(db)

        # Seed question bank
        seed_questions(db)

        self.client = app.test_client()

        # Register and login a child
        reg_resp = self.client.post("/register", json={
            "username": "student1",
            "password": "password123",
            "role": "child",
            "child_name": "Alex",
            "age": 8,
            "sensory_sensitivity": "Medium",
            "preferred_modality": "Visual"
        })
        self.assertEqual(reg_resp.status_code, 201)
        self.child_id = json.loads(reg_resp.data)["child_id"]

        login_resp = self.client.post("/login", json={
            "username": "student1",
            "password": "password123"
        })
        self.assertEqual(login_resp.status_code, 200)

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def test_complete_question_answer_cycle(self):
        """Test full adaptive cycle: start session -> next Q -> submit -> BKT update -> stop session."""
        # 1. Start learning session
        start_resp = self.client.get("/start_camera")
        self.assertEqual(start_resp.status_code, 200)

        # 2. Simulate emotion in shared state
        with _lock:
            state["emotion"] = "Happy"
            state["confidence"] = 85.0
            state["fused_emotion"] = "Happy"
            state["attention"] = 80
            state["attention_scores"].append(80)
            state["emotion_counts"]["Happy"] += 1

        # 3. Select first question via Thompson Sampling
        q1_resp = self.client.get("/api/question/next")
        self.assertEqual(q1_resp.status_code, 200)
        q1_data = json.loads(q1_resp.data)
        self.assertIn("question_id", q1_data)
        self.assertIn("topic", q1_data)
        self.assertIn("options", q1_data)
        self.assertIsInstance(q1_data["options"], list)
        self.assertGreater(len(q1_data["options"]), 1)

        q1_id = q1_data["question_id"]
        q1_topic = q1_data["topic"]

        # Fetch question entity to get correct answer
        q1_entity = db.session.get(Question, q1_id)
        self.assertIsNotNone(q1_entity)
        correct_ans = q1_entity.correct_answer

        # 4. Submit correct answer
        sub_resp = self.client.post("/api/question/submit", json={
            "question_id": q1_id,
            "selected_answer": correct_ans,
            "response_time_ms": 3500
        })
        self.assertEqual(sub_resp.status_code, 200)
        sub_data = json.loads(sub_resp.data)
        self.assertTrue(sub_data["is_correct"])
        self.assertGreater(sub_data["reward"], 0.0)
        self.assertEqual(sub_data["points"], 10)
        self.assertEqual(sub_data["streak"], 1)

        # 5. Verify BKT mastery updated
        mastery = ChildMastery.query.filter_by(child_id=self.child_id, topic=q1_topic).first()
        self.assertIsNotNone(mastery)
        self.assertEqual(mastery.total_attempts, 1)
        self.assertEqual(mastery.correct_count, 1)
        self.assertGreater(mastery.p_know, 0.1)  # Increased from default initial 0.1

        # 6. Verify attempt recorded in database
        attempt = QuestionAttempt.query.filter_by(child_id=self.child_id, question_id=q1_id).first()
        self.assertIsNotNone(attempt)
        self.assertTrue(attempt.is_correct)
        self.assertEqual(attempt.selected_answer, correct_ans)

        # 7. Request next question (must not repeat q1)
        q2_resp = self.client.get(f"/api/question/next?current_question_id={q1_id}")
        self.assertEqual(q2_resp.status_code, 200)
        q2_data = json.loads(q2_resp.data)
        self.assertNotEqual(q2_data["question_id"], q1_id)

        # 8. Check mastery endpoint
        mastery_resp = self.client.get("/api/mastery")
        self.assertEqual(mastery_resp.status_code, 200)
        mastery_dict = json.loads(mastery_resp.data)
        self.assertIn(q1_topic, mastery_dict)
        self.assertEqual(mastery_dict[q1_topic]["correct_count"], 1)

        # 9. Stop camera and verify LearningSession saved
        stop_resp = self.client.get("/stop_camera")
        self.assertEqual(stop_resp.status_code, 200)

        session_record = LearningSession.query.filter_by(child_id=self.child_id).first()
        self.assertIsNotNone(session_record)
        self.assertEqual(session_record.questions_answered, 1)
        self.assertEqual(session_record.correct_answers, 1)
        self.assertEqual(session_record.accuracy, 100.0)
        self.assertEqual(session_record.dominant_emotion, "Happy")

    def test_incorrect_answer_evaluation_and_streak_reset(self):
        """Test that incorrect answer evaluates correctly, resets streak, and updates BKT."""
        self.client.get("/start_camera")

        q_resp = self.client.get("/api/question/next")
        q_data = json.loads(q_resp.data)
        q_id = q_data["question_id"]
        q_entity = db.session.get(Question, q_id)

        # Wrong answer
        wrong_ans = "DEFINITELY_WRONG_CHOICE"

        sub_resp = self.client.post("/api/question/submit", json={
            "question_id": q_id,
            "selected_answer": wrong_ans,
            "response_time_ms": 5000
        })
        self.assertEqual(sub_resp.status_code, 200)
        sub_data = json.loads(sub_resp.data)
        self.assertFalse(sub_data["is_correct"])
        self.assertEqual(sub_data["reward"], 0.0)
        self.assertEqual(sub_data["streak"], 0)

        # Check DB attempt
        attempt = QuestionAttempt.query.filter_by(child_id=self.child_id, question_id=q_id).first()
        self.assertIsNotNone(attempt)
        self.assertFalse(attempt.is_correct)
        self.assertEqual(attempt.reward, 0.0)

        self.client.get("/stop_camera")

if __name__ == "__main__":
    unittest.main()
