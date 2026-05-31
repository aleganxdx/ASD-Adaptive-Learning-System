"""
Automated Test Suite for Teacher Dashboard & Analytics System
==============================================================
Runs unit tests within the Flask application context.
"""

import os
import sys
import unittest
import json
from datetime import datetime, timedelta

# Add backend directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app import app, db, state, _lock
from auth import User, ChildProfile, TeacherChildMap, LearningSession
from question_engine import init_question_engine

class TestTeacherDashboard(unittest.TestCase):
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
        db.session.query(TeacherChildMap).delete()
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
        # 1. Teacher
        self.client.post("/register", json={"username": "teacher1", "password": "password123", "role": "teacher"})
        # 2. Child
        self.client.post("/register", json={
            "username": "child1", "password": "password123", "role": "child",
            "child_name": "Test Child", "age": 8, "sensory_sensitivity": "Low", "preferred_modality": "Visual"
        })
        # 3. Parent (non-teacher)
        self.client.post("/register", json={"username": "parent1", "password": "password123", "role": "parent"})

        # Assign child to teacher
        teacher = User.query.filter_by(username="teacher1").first()
        child_profile = ChildProfile.query.filter_by(child_id="ASD001").first()
        
        assignment = TeacherChildMap(teacher_user_id=teacher.id, child_id="ASD001")
        db.session.add(assignment)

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
        """Test that unauthorized roles cannot access teacher dashboard APIs."""
        # 1. No login
        resp = self.client.get("/api/teacher/children", headers={"Accept": "application/json"})
        self.assertEqual(resp.status_code, 401)

        # 2. Login as Parent
        self.client.post("/login", json={"username": "parent1", "password": "password123"})
        resp = self.client.get("/api/teacher/children")
        self.assertEqual(resp.status_code, 403)
        
        resp = self.client.get("/api/teacher/analytics")
        self.assertEqual(resp.status_code, 403)

    def test_teacher_children_list_api(self):
        """Test GET /api/teacher/children returns expected summary metrics."""
        self.client.post("/login", json={"username": "teacher1", "password": "password123"})
        resp = self.client.get("/api/teacher/children")
        self.assertEqual(resp.status_code, 200)
        
        data = json.loads(resp.data)
        self.assertEqual(len(data), 1)
        
        child = data[0]
        self.assertEqual(child["child_id"], "ASD001")
        self.assertEqual(child["child_name"], "Test Child")
        self.assertEqual(child["current_mastery"], 80)
        self.assertEqual(child["accuracy"], 100.0) # 1 attempt, 1 correct
        self.assertIsNotNone(child["last_session_date"])
        self.assertEqual(child["total_questions_answered"], 1)

    def test_teacher_child_detail_api(self):
        """Test GET /api/teacher/child/<child_id> returns detailed progress and badges."""
        self.client.post("/login", json={"username": "teacher1", "password": "password123"})
        
        # 1. Valid child
        resp = self.client.get("/api/teacher/child/ASD001")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        
        self.assertEqual(data["child_id"], "ASD001")
        self.assertEqual(data["overall_mastery"], 80)
        self.assertEqual(data["accuracy"], 100.0)
        self.assertEqual(data["session_count"], 1)
        self.assertEqual(data["questions_completed"], 1)
        self.assertEqual(data["current_streak"], 1)
        self.assertEqual(data["topic_mastery"]["Colours"], 80)
        
        # Verify Attention Guru badge since seeded session has average attention = 85
        badge_names = [b["name"] for b in data["badges"]]
        self.assertIn("Attention Guru", badge_names)

        # 2. Invalid child ID
        resp = self.client.get("/api/teacher/child/ASD999")
        self.assertEqual(resp.status_code, 403) # Unauthorized because not assigned to teacher

    def test_teacher_analytics_overview_api(self):
        """Test GET /api/teacher/analytics returns overall class averages."""
        self.client.post("/login", json={"username": "teacher1", "password": "password123"})
        resp = self.client.get("/api/teacher/analytics")
        self.assertEqual(resp.status_code, 200)
        
        data = json.loads(resp.data)
        self.assertEqual(data["total_assigned_children"], 1)
        self.assertEqual(data["total_sessions"], 1)
        self.assertEqual(data["average_mastery"], 80.0)
        self.assertEqual(data["average_accuracy"], 100.0)
        self.assertEqual(data["total_questions_answered"], 1)

    def test_teacher_sessions_history_api(self):
        """Test GET /api/teacher/sessions/<child_id> returns session history."""
        self.client.post("/login", json={"username": "teacher1", "password": "password123"})
        resp = self.client.get("/api/teacher/sessions/ASD001")
        self.assertEqual(resp.status_code, 200)
        
        data = json.loads(resp.data)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["child_id"], "ASD001")
        self.assertEqual(data[0]["duration"], 120)
        self.assertEqual(data[0]["dominant_emotion"], "Happy")

    def test_session_saving_on_stop_camera(self):
        """Test that stopping the camera creates a session record in the database."""
        # Log in as a child
        self.client.post("/login", json={"username": "child1", "password": "password123"})
        
        # Start camera session
        self.client.get("/start_camera")
        
        # Simulate process thread writing attention scores and emotion counts
        with _lock:
            state["attention_scores"] = [70, 80, 90]
            state["emotion_counts"] = {"Happy": 2, "Neutral": 1, "Sad": 0, "Angry": 0}
            state["session_seconds"] = 45

        # Stop camera session
        resp = self.client.get("/stop_camera")
        self.assertEqual(resp.status_code, 200)

        # Verify a new session was created in the database
        sessions = LearningSession.query.filter_by(child_id="ASD001").order_by(LearningSession.session_date.desc()).all()
        # We had 1 seeded session, so now we should have 2
        self.assertEqual(len(sessions), 2)
        
        latest_sess = sessions[0]
        self.assertEqual(latest_sess.duration, 45)
        self.assertEqual(latest_sess.dominant_emotion, "Happy")
        self.assertEqual(latest_sess.average_attention, 80) # (70+80+90)/3 = 80

if __name__ == "__main__":
    unittest.main()
