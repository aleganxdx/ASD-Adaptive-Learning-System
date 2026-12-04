"""
Manual Adaptive Learning Verification Script (Phase K19)

Functional verification procedure for consenting adult project team members.
Do NOT collect data from children.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from app import app, db
from auth import run_migrations
from question_engine import Question, calculate_experimental_reward, seed_questions, select_next_question_experimental, update_bkt


def main():
    app.config["TESTING"] = True
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
    with app.app_context():
        db.create_all()
        run_migrations(db)
        seed_questions(db)
        served = []
        child_id = "ADULT_DEMO_01"
        print("=== Manual Adaptive Learning Walkthrough (Experimental Policy) ===")
        for step in range(1, 6):
            q = select_next_question_experimental(child_id, served_question_ids=served)
            is_corr = step != 2  # simulate 1 incorrect on step 2
            m_rec = update_bkt(child_id, q.topic, is_corr)
            rew = calculate_experimental_reward(is_corr)
            print(f"Step {step}: topic={q.topic}, diff={q.difficulty}, correct={is_corr}, mastery={m_rec.p_know:.4f}, reward={rew}")


if __name__ == "__main__":
    main()
