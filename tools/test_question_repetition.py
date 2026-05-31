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
    def setUp(self):
        self.app = app.test_client()
        self.app_context = app.app_context()
        self.app_context.push()
        
        # Only initialize the engine models once
        if question_engine.Question is None:
            init_question_engine(db)
        
        # Ensure tables exist
        db.create_all()
        
        # Clear existing questions for clean test environment
        question_engine.Question.query.delete()
        db.session.commit()
        
        # Seed standard question bank
        seed_questions(db)
        
        # Start transaction
        self.transaction = db.session.begin_nested()

    def tearDown(self):
        db.session.rollback()
        db.session.close()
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
        
        # Serve first question (Colours)
        q = select_next_question(child_id, emotion="Neutral", attention=50, current_question_id=None, served_question_ids=served)
        self.assertIsNotNone(q)
        served.append(q.question_id)
        
        # Serve second question (Colours)
        q_next = select_next_question(child_id, emotion="Neutral", attention=50, current_question_id=q.question_id, served_question_ids=served)
        self.assertIsNotNone(q_next)
        self.assertNotEqual(q.question_id, q_next.question_id)
        served.append(q_next.question_id)
        
        # Serve third question: Colours is now exhausted, so it must fallback to Shapes (q3)!
        q_third = select_next_question(child_id, emotion="Neutral", attention=50, current_question_id=q_next.question_id, served_question_ids=served)
        self.assertIsNotNone(q_third)
        self.assertEqual(q_third.question_id, "q3")
        served.append(q_third.question_id)
        
        # All 3 are now exhausted. Serving again must reset the served list in-place.
        q_fourth = select_next_question(child_id, emotion="Neutral", attention=50, current_question_id="q3", served_question_ids=served)
        self.assertIsNotNone(q_fourth)
        # Should reset served list and return q1 or q2 (cannot return current_question_id which is q3)
        self.assertIn(q_fourth.question_id, ["q1", "q2"])
        # Ensure served list was cleared/reset (or contains only the newly chosen question)
        self.assertLessEqual(len(served), 1)

if __name__ == "__main__":
    unittest.main()
