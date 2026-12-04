# Security and Privacy Audit (Phase L13)

## 1. Authentication & Authorization
- **Password Hashing**: `flask_bcrypt` (`bcrypt` hashes in `users.password`); no plaintext password storage.
- **Session & Route Protection**: `@login_required` protects learning, dashboard, camera, and question APIs; parent/teacher dashboards enforce `ParentChildMap` and `TeacherChildMap` ownership checks (verified by `test_unauthorized_access` in `test_parent_dashboard.py` and `test_teacher_dashboard.py`).
- **Configuration Security**: `SECRET_KEY` reads from environment (`os.environ.get("SECRET_KEY", ...)`), `app.run(debug=False, use_reloader=False, ...)` disables Flask debugger in production. Deployment guide requires setting a strong `SECRET_KEY` in `.env` (which is git-ignored).

## 2. Request Validation
- **Upload Size Limit**: `app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024` (16 MB cap).
- **Audio Validation**: `/api/voice-emotion` rejects missing files and `<44`-byte empty/corrupted WAV headers with HTTP `400`, and cleans up temporary WAV files in a `finally:` block.
- **SQL & JSON Safety**: SQLAlchemy ORM parameterized queries throughout; invalid `question_id` returns `404` with zero state mutation.

## 3. Child Privacy & Data Minimisation
- **Derived Observations Only**: Database stores `EmotionLog` labels/confidences and `LearningSession` summaries — raw webcam video frames and raw microphone audio clips are **not** persisted to disk or DB.
- **Non-Punitive Design**: Missing camera/mic never penalizes academic mastery or rewards.
- **Disclaimer**: Engineering privacy controls are documented; formal legal/regulatory compliance (e.g., COPPA/GDPR/DPDP) requires institutional review before child deployment.
