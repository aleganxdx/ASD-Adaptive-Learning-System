import unittest
import os
import sys
import json
import io

# Ensure backend is in python path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "backend"))

from app import app, db
import question_engine
from question_engine import init_question_engine, select_next_question, seed_questions

class TestQuestionRepetition(unittest.TestCase):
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

        # Drop + recreate tables for clean test environment
        db.drop_all()
        db.create_all()

        # Seed standard question bank
        seed_questions(db)

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def test_no_immediate_question_repetition(self):
        """Test that questions do not repeat and are accumulated in served_question_ids."""
        served = []
        child_id = "ASD001"
        current_id = None
        
        # Fetch 5 questions in a row
        for _ in range(5):
            q = select_next_question(
                child_id, emotion="Neutral", attention=50,
                current_question_id=current_id, served_question_ids=served
            )
            self.assertIsNotNone(q)
            self.assertNotIn(q.question_id, served[:-1] if served else [])
            current_id = q.question_id
            served.append(current_id)
            
        # Ensure they are all unique
        self.assertEqual(len(served), len(set(served)))

    def test_pool_exhaustion_and_reset(self):
        """Test pool exhaustion: switches topics and clears list in-place if all exhausted."""
        # Clear standard questions
        question_engine.Question.query.delete()
        
        q1 = question_engine.Question(question_id="q1", topic="Colours", difficulty=1, question_type="mc", question_text="Q1", options="[]", correct_answer="A")
        q2 = question_engine.Question(question_id="q2", topic="Colours", difficulty=1, question_type="mc", question_text="Q2", options="[]", correct_answer="B")
        q3 = question_engine.Question(question_id="q3", topic="Shapes", difficulty=1, question_type="mc", question_text="Q3", options="[]", correct_answer="C")
        db.session.add_all([q1, q2, q3])
        db.session.commit()
        
        served = []
        child_id = "ASD001"
        
        # Serve first question
        q1_res = select_next_question(child_id, emotion="Neutral", attention=50, current_question_id=None, served_question_ids=served)
        self.assertIsNotNone(q1_res)
        served.append(q1_res.question_id)
        
        # Serve second question (must not repeat first)
        q2_res = select_next_question(child_id, emotion="Neutral", attention=50, current_question_id=q1_res.question_id, served_question_ids=served)
        self.assertIsNotNone(q2_res)
        self.assertNotEqual(q1_res.question_id, q2_res.question_id)
        served.append(q2_res.question_id)
        
        # Serve third question: remaining unserved question must be chosen
        q3_res = select_next_question(child_id, emotion="Neutral", attention=50, current_question_id=q2_res.question_id, served_question_ids=served)
        self.assertIsNotNone(q3_res)
        self.assertNotIn(q3_res.question_id, [q1_res.question_id, q2_res.question_id])
        served.append(q3_res.question_id)
        
        # All 3 distinct questions must have been served
        self.assertEqual(set(served), {"q1", "q2", "q3"})
        
        # All 3 are now exhausted. Serving again must reset the served list in-place.
        q4_res = select_next_question(child_id, emotion="Neutral", attention=50, current_question_id=q3_res.question_id, served_question_ids=served)
        self.assertIsNotNone(q4_res)
        # Should not repeat the current question
        self.assertNotEqual(q4_res.question_id, q3_res.question_id)
        # Ensure served list was cleared/reset (contains only the newly chosen question)
        self.assertLessEqual(len(served), 1)

if __name__ == "__main__":
    unittest.main()
