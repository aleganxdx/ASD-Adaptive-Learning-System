import json
import os
import sys
import time

import psutil
from sqlalchemy.pool import StaticPool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import config
from app import app, db
from auth import run_migrations
from question_engine import Question, seed_questions

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_JSON = os.path.join(PROJECT_ROOT, "model", "experiment_l", "production_runtime_benchmark.json")


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    proc = psutil.Process(os.getpid())
    rss_start = proc.memory_info().rss / (1024 * 1024)

    if not getattr(app, "_test_db_initialized", False):
        app.config["TESTING"] = True
        app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"connect_args": {"check_same_thread": False}, "poolclass": StaticPool}
        app.extensions.pop("sqlalchemy", None)
        db.init_app(app)
        app._test_db_initialized = True

    q_lats, sub_lats = [], []
    errors = 0
    t_bench0 = time.perf_counter()

    with app.app_context():
        db.drop_all()
        db.create_all()
        run_migrations(db)
        seed_questions(db)
        client = app.test_client()
        with client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["child_id"] = "BENCH_CHILD"
            sess["username"] = "bench"
            sess["role"] = "child"

        client.get("/start_camera")
        for _ in range(30):
            t0 = time.perf_counter()
            r1 = client.get("/api/question/next")
            q_lats.append((time.perf_counter() - t0) * 1000.0)
            if r1.status_code != 200:
                errors += 1
                continue
            qd = json.loads(r1.data.decode("utf-8"))
            t1 = time.perf_counter()
            r2 = client.post("/api/question/submit", json={"question_id": qd["question_id"], "selected_answer": qd["correct_answer"], "response_time_ms": 3000})
            sub_lats.append((time.perf_counter() - t1) * 1000.0)
            if r2.status_code != 200:
                errors += 1
        client.get("/stop_camera")

    import numpy as np
    rss_end = proc.memory_info().rss / (1024 * 1024)
    res = {
        "active_config": config.get_active_production_config(),
        "requests": len(q_lats) + len(sub_lats),
        "errors": errors,
        "elapsed_sec": round(time.perf_counter() - t_bench0, 2),
        "question_next_mean_ms": round(float(np.mean(q_lats)), 2),
        "question_next_p95_ms": round(float(np.percentile(q_lats, 95)), 2),
        "question_submit_mean_ms": round(float(np.mean(sub_lats)), 2),
        "question_submit_p95_ms": round(float(np.percentile(sub_lats, 95)), 2),
        "rss_start_mb": round(rss_start, 1),
        "rss_end_mb": round(rss_end, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
