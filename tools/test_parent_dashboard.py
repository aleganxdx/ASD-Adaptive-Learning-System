"""
Automated Test Suite for Parent Dashboard & Progress Reporting System
=====================================================================
Runs unit tests within the Flask application context.
"""

import os
import sys
import unittest
import json
from datetime import datetime, timedelta

# Add backend directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app import app, db
from auth import User, ChildProfile, ParentChildMap, LearningSession
from question_engine import init_question_engine

class TestParentDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Initialize question engine models once
        init_question_engine(db)

    def setUp(self):
        # Configure app for testing
        app.config["TESTING"] = True
        app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        self.app_context = app.app_context()
        self.app_context.push()
        
        # Create all tables
        db.create_all()
        
        # Import models locally after initialization
        from question_engine import Question, QuestionAttempt, ChildMastery
        self.Question = Question
        self.QuestionAttempt = QuestionAttempt
        self.ChildMastery = ChildMastery
        
        # Clean up database to avoid unique constraint violations
        db.session.query(self.QuestionAttempt).delete()
        db.session.query(self.ChildMastery).delete()
        db.session.query(LearningSession).delete()
        db.session.query(ParentChildMap).delete()
        db.session.query(ChildProfile).delete()
        db.session.query(User).delete()
        db.session.query(self.Question).delete()
        db.session.commit()
        
        self.client = app.test_client()

        # Seed standard questions
        q1 = self.Question(
            question_id="colours_easy_001",
            topic="Colours",
            difficulty=1,
            question_type="colour_identification",
            question_text="What colour is this? 🔴",
            options=json.dumps(["Red", "Blue", "Green", "Yellow"]),
            correct_answer="Red",
            sensory_load="low",
            estimated_time=10
        )
        db.session.add(q1)
        db.session.commit()

        # Register users
        # 1. Parent
        self.client.post("/register", json={"username": "parent1", "password": "password123", "role": "parent"})
        # 2. Child
        self.client.post("/register", json={
            "username": "child1", "password": "password123", "role": "child",
            "child_name": "Test Child", "age": 8, "sensory_sensitivity": "Low", "preferred_modality": "Visual"
        })
        # 3. Teacher (non-parent)
        self.client.post("/register", json={"username": "teacher1", "password": "password123", "role": "teacher"})

        # Link child to parent
        parent = User.query.filter_by(username="parent1").first()
        child_profile = ChildProfile.query.filter_by(child_id="ASD001").first()
        
        link = ParentChildMap(parent_user_id=parent.id, child_id="ASD001")
        db.session.add(link)

        # Seed a child mastery record
        mastery = self.ChildMastery(child_id="ASD001", topic="Colours", p_know=0.8, total_attempts=5, correct_count=4)
        db.session.add(mastery)

        # Seed a historical learning session
        session_date = datetime.utcnow() - timedelta(days=2)
        sess = LearningSession(
            child_id="ASD001",
            session_date=session_date,
            duration=120,
            questions_answered=5,
            correct_answers=4,
            accuracy=80.0,
            dominant_emotion="Happy",
            average_attention=85,
            overall_mastery=80
        )
        db.session.add(sess)

        # Seed attempts
        att = self.QuestionAttempt(
            child_id="ASD001",
            question_id="colours_easy_001",
            selected_answer="Red",
            is_correct=True,
            response_time=4000,
            reward=1.0,
            timestamp=session_date
        )
        db.session.add(att)
        db.session.commit()

    def tearDown(self):
        db.session.rollback()
        self.app_context.pop()

    def test_unauthorized_access(self):
        """Test that unauthorized roles cannot access parent dashboard APIs."""
        # 1. No login
        resp = self.client.get("/api/parent/children", headers={"Accept": "application/json"})
        self.assertEqual(resp.status_code, 401)

        # 2. Login as Teacher
        self.client.post("/login", json={"username": "teacher1", "password": "password123"})
        resp = self.client.get("/api/parent/children")
        self.assertEqual(resp.status_code, 403)
        
        resp = self.client.get("/api/parent/progress/ASD001")
        self.assertEqual(resp.status_code, 403)

    def test_parent_children_list_api(self):
        """Test GET /api/parent/children returns expected mapped children."""
        self.client.post("/login", json={"username": "parent1", "password": "password123"})
        resp = self.client.get("/api/parent/children")
        self.assertEqual(resp.status_code, 200)
        
        data = json.loads(resp.data)
        self.assertEqual(len(data), 1)
        
        child = data[0]
        self.assertEqual(child["child_id"], "ASD001")
        self.assertEqual(child["child_name"], "Test Child")

    def test_parent_child_detail_api(self):
        """Test GET /api/parent/child/<child_id> returns basic details."""
        self.client.post("/login", json={"username": "parent1", "password": "password123"})
        
        # 1. Linked child
        resp = self.client.get("/api/parent/child/ASD001")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertEqual(data["child_id"], "ASD001")
        self.assertEqual(data["child_name"], "Test Child")

        # 2. Non-linked child ID
        resp = self.client.get("/api/parent/child/ASD999")
        self.assertEqual(resp.status_code, 403)

    def test_parent_child_progress_api(self):
        """Test GET /api/parent/progress/<child_id> returns parent-friendly progress and insights."""
        self.client.post("/login", json={"username": "parent1", "password": "password123"})
        resp = self.client.get("/api/parent/progress/ASD001")
        self.assertEqual(resp.status_code, 200)
        
        data = json.loads(resp.data)
        self.assertEqual(data["child_id"], "ASD001")
        self.assertEqual(data["overall_mastery"], 80)
        self.assertEqual(data["accuracy"], 100.0) # 1 correct attempt
        self.assertEqual(data["session_count"], 1)
        self.assertEqual(data["questions_completed"], 1)
        self.assertEqual(data["current_streak"], 1)
        self.assertEqual(data["topic_progress"]["Colours"], 80)
        
        # Verify parent-friendly learning insights exist
        self.assertTrue(len(data["insights"]) > 0)
        insights_str = " ".join(data["insights"])
        self.assertIn("Colours", insights_str)

    def test_parent_sessions_history_api(self):
        """Test GET /api/parent/sessions/<child_id> returns session history."""
        self.client.post("/login", json={"username": "parent1", "password": "password123"})
        resp = self.client.get("/api/parent/sessions/ASD001")
        self.assertEqual(resp.status_code, 200)
        
        data = json.loads(resp.data)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["child_id"], "ASD001")
        self.assertEqual(data[0]["duration"], 120)
        self.assertEqual(data[0]["dominant_emotion"], "Happy")

    def test_parent_badges_api(self):
        """Test GET /api/parent/badges/<child_id> returns milestones."""
        self.client.post("/login", json={"username": "parent1", "password": "password123"})
        resp = self.client.get("/api/parent/badges/ASD001")
        self.assertEqual(resp.status_code, 200)
        
        data = json.loads(resp.data)
        self.assertTrue(len(data) > 0)
        
        badge_names = [b["name"] for b in data]
        self.assertIn("First Session Completed", badge_names)

if __name__ == "__main__":
    unittest.main()
