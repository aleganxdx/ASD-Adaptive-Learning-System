import os
import random
import sys
import unittest
from sqlalchemy.pool import StaticPool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app import app, db
from auth import run_migrations
from question_engine import (
    ChildMastery,
    Question,
    QuestionAttempt,
    calculate_experimental_reward,
    seed_questions,
    select_next_question_experimental,
    update_bkt,
)


class TestAdaptiveLearningScenarios(unittest.TestCase):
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

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.ctx.pop()

    def test_reward_invariance_and_difficulty_progression(self):
        # Correct answers with Angry, Sad, Happy, Neutral all get 1.0
        self.assertEqual(calculate_experimental_reward(True), 1.0)
        self.assertEqual(calculate_experimental_reward(False), 0.0)

        # Cold-start selects Easy (1)
        served = []
        q1 = select_next_question_experimental("S_NEW", served_question_ids=served, rng=random.Random(1))
        self.assertIsNotNone(q1)
        self.assertEqual(q1.difficulty, 1)

        # High mastery progresses to Hard (3)
        for t in ("Colours", "Shapes", "Social Recognition"):
            for _ in range(10):
                update_bkt("S_HIGH", t, True)
        q_high = select_next_question_experimental("S_HIGH", served_question_ids=[], rng=random.Random(1))
        self.assertEqual(q_high.difficulty, 3)

    def test_pool_exhaustion_and_student_isolation(self):
        all_qids = [q.question_id for q in Question.query.all()]
        served = list(all_qids)
        q = select_next_question_experimental("S_EXH", served_question_ids=served, rng=random.Random(2))
        self.assertIsNotNone(q)
        # Pool was reset and repopulated with 1 question
        self.assertEqual(len(served), 1)

        update_bkt("STU_1", "Colours", True)
        m2 = ChildMastery.query.filter_by(child_id="STU_2", topic="Colours").first()
        self.assertIsNone(m2)


if __name__ == "__main__":
    unittest.main()
