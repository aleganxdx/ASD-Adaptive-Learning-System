import json
import os
import sys
import unittest
from sqlalchemy.pool import StaticPool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app import app, db
from auth import ChildProfile, ParentChildMap, TeacherChildMap, User, run_migrations
from question_engine import Question, seed_questions


class TestUIDashboards(unittest.TestCase):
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

        u_stu = User(username="u_stu", password="x", role="child")
        u_par = User(username="u_par", password="x", role="parent")
        u_tea = User(username="u_tea", password="x", role="teacher")
        u_tea2 = User(username="u_tea2", password="x", role="teacher")
        db.session.add_all([u_stu, u_par, u_tea, u_tea2])
        db.session.flush()
        self.u_par_id = u_par.id
        self.u_tea_id = u_tea.id
        self.u_tea2_id = u_tea2.id

        cp = ChildProfile(child_id="UI001", user_id=u_stu.id, child_name="Alex", age=7, sensory_sensitivity="Low", preferred_modality="Visual")
        db.session.add(cp)
        db.session.add(ParentChildMap(parent_user_id=u_par.id, child_id="UI001"))
        db.session.add(TeacherChildMap(teacher_user_id=u_tea.id, child_id="UI001"))
        db.session.commit()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.ctx.pop()

    def test_auth_and_dashboard_html_render(self):
        self.assertEqual(self.client.get("/login").status_code, 200)
        self.assertEqual(self.client.get("/register_page").status_code, 200)
        with self.client.session_transaction() as sess:
            sess["user_id"] = self.u_par_id
            sess["username"] = "u_par"
            sess["role"] = "parent"
        r_par = self.client.get("/parent/dashboard")
        self.assertEqual(r_par.status_code, 200)
        self.assertIn(b"design-system.css", r_par.data)

        with self.client.session_transaction() as sess:
            sess["user_id"] = self.u_tea_id
            sess["username"] = "u_tea"
            sess["role"] = "teacher"
        r_tea = self.client.get("/teacher/dashboard")
        self.assertEqual(r_tea.status_code, 200)
        self.assertIn(b"Question Bank", r_tea.data)

    def test_parent_filtered_analytics_empty_and_csv(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = self.u_par_id
            sess["username"] = "u_par"
            sess["role"] = "parent"

        r = self.client.get("/api/parent/analytics/UI001?range=weekly")
        self.assertEqual(r.status_code, 200)
        d = json.loads(r.data.decode("utf-8"))
        self.assertEqual(d["session_count"], 0)
        self.assertFalse(d["engagement_summary"]["available"])

        r_csv = self.client.get("/api/parent/report/UI001/csv?range=all")
        self.assertEqual(r_csv.status_code, 200)
        self.assertIn("text/csv", r_csv.content_type)

        # Unlinked child -> 403
        self.assertEqual(self.client.get("/api/parent/analytics/NOPE99").status_code, 403)

    def test_teacher_notes_topic_analytics_and_questions(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = self.u_tea_id
            sess["username"] = "u_tea"
            sess["role"] = "teacher"

        # Notes CRUD
        r_post = self.client.post("/api/teacher/notes/UI001", json={"note_text": "Practiced Shapes"})
        self.assertEqual(r_post.status_code, 201)
        nid = json.loads(r_post.data.decode("utf-8"))["id"]
        self.assertEqual(len(json.loads(self.client.get("/api/teacher/notes/UI001").data.decode("utf-8"))), 1)
        self.assertEqual(self.client.put(f"/api/teacher/notes/UI001/{nid}", json={"note_text": "Updated note"}).status_code, 200)

        # Other teacher cannot read or delete
        with self.client.session_transaction() as sess:
            sess["user_id"] = self.u_tea2_id
            sess["username"] = "u_tea2"
            sess["role"] = "teacher"
        self.assertEqual(self.client.get("/api/teacher/notes/UI001").status_code, 403)
        self.assertEqual(self.client.delete(f"/api/teacher/notes/UI001/{nid}").status_code, 404)

        # Switch back to teacher 1 for topic analytics & questions
        with self.client.session_transaction() as sess:
            sess["user_id"] = self.u_tea_id
            sess["username"] = "u_tea"
            sess["role"] = "teacher"
        self.assertEqual(self.client.get("/api/teacher/topic-analytics").status_code, 200)
        r_q = self.client.post("/api/teacher/questions", json={
            "topic": "Colours", "difficulty": 1, "question_text": "Pick green",
            "options": ["Green", "Red"], "correct_answer": "Green",
        })
        self.assertEqual(r_q.status_code, 201)
        self.assertEqual(self.client.post("/api/teacher/questions", json={"topic": "Invalid"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
