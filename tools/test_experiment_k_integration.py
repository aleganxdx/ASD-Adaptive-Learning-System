import json
import os
import sys
import unittest
from sqlalchemy.pool import StaticPool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import config
from app import app, db
from auth import run_migrations
from question_engine import ChildMastery, Question, QuestionAttempt, seed_questions


class TestExperimentKIntegration(unittest.TestCase):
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

    def test_production_defaults_preserved(self):
        self.assertTrue(config.ENABLE_EXPERIMENTAL_ADAPTATION)
        self.assertEqual(config.BKT_PARAMETER_MODE, "production")
        self.assertEqual(config.BANDIT_REWARD_MODE, "binary_correctness")
        self.assertEqual(config.ADAPTIVE_POLICY_MODE, "mastery_constrained_thompson")

    def test_flask_question_submit_and_invalid_id(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["child_id"] = "K_CHILD_1"
            sess["username"] = "kchild1"
            sess["role"] = "child"

        q = Question.query.first()
        resp = self.client.post(
            "/api/question/submit",
            json={"question_id": q.question_id, "selected_answer": q.correct_answer, "response_time_ms": 2500},
        )
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data.decode("utf-8"))
        self.assertTrue(data["is_correct"])

        bad = self.client.post(
            "/api/question/submit",
            json={"question_id": "NONEXISTENT_Q_999", "selected_answer": "Blue", "response_time_ms": 1000},
        )
        self.assertEqual(bad.status_code, 404)
        self.assertEqual(QuestionAttempt.query.filter_by(child_id="K_CHILD_1").count(), 1)


if __name__ == "__main__":
    unittest.main()
