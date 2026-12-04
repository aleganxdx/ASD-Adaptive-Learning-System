import os
import sys
import unittest
from sqlalchemy.pool import StaticPool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app import app, db
from question_engine import ChildMastery, update_bkt


def ref_p_correct(L, G, S):
    return L * (1.0 - S) + (1.0 - L) * G


def ref_bkt_step(L, T, G, S, is_correct):
    if is_correct:
        denom = L * (1.0 - S) + (1.0 - L) * G
        post = (L * (1.0 - S)) / denom if denom > 0 else L
    else:
        denom = L * S + (1.0 - L) * (1.0 - G)
        post = (L * S) / denom if denom > 0 else L
    nxt = post + (1.0 - post) * T
    return max(0.01, min(0.99, nxt))


class TestExperimentKBKT(unittest.TestCase):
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

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.ctx.pop()

    def test_exact_bkt_equations_and_pre_answer_prediction(self):
        L, T, G, S = 0.1, 0.1, 0.25, 0.1
        seq = [True, False, True, True, False, True, True, True]
        for obs in seq:
            p_pred = ref_p_correct(L, G, S)
            self.assertGreaterEqual(p_pred, 0.0)
            self.assertLessEqual(p_pred, 1.0)
            rec = update_bkt("S1", "Colours", obs)
            L = ref_bkt_step(L, T, G, S, obs)
            self.assertAlmostEqual(rec.p_know, L, places=6)

    def test_bounds_and_long_sequence_stability(self):
        for _ in range(100):
            rec = update_bkt("S_LONG", "Shapes", True)
            self.assertGreaterEqual(rec.p_know, 0.01)
            self.assertLessEqual(rec.p_know, 0.99)
        self.assertAlmostEqual(rec.p_know, 0.99, places=4)

        for _ in range(100):
            rec = update_bkt("S_LOW", "Shapes", False)
            self.assertGreaterEqual(rec.p_know, 0.01)
            self.assertLessEqual(rec.p_know, 0.99)

    def test_topic_and_student_independence(self):
        update_bkt("A", "Colours", True)
        update_bkt("A", "Colours", True)
        m_a_shapes = ChildMastery.query.filter_by(child_id="A", topic="Shapes").first()
        m_b_colours = ChildMastery.query.filter_by(child_id="B", topic="Colours").first()
        self.assertIsNone(m_a_shapes)
        self.assertIsNone(m_b_colours)


if __name__ == "__main__":
    unittest.main()
