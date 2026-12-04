# Experiment J: Existing Engagement System Audit (Phase J0)

## 1. Exact Mathematical Formulation (`backend/multimodal.py:30-77`)

When `model/engagement_model.joblib` is absent (verified: **not present** in `model/`), `engagement_score()` computes a weighted arithmetic average over available signals:

$$\text{score} = \text{round}\left(\frac{\sum_{i \in \mathcal{A}} v_i \cdot w_i}{\sum_{i \in \mathcal{A}} w_i}\right)$$

| Feature | Condition for Inclusion | Value $v_i \in [0, 100]$ | Weight $w_i$ |
|---|---|---|---|
| `face` | `face_emotion in ATTENTION_MAP and face_confidence > 0` | `Happy=90, Neutral=65, Sad=35, Angry=10` | `0.30 * min(1.0, face_confidence)` |
| `voice` | `voice_emotion in ATTENTION_MAP and voice_confidence > 0` | `Happy=90, Neutral=65, Sad=35, Angry=10` | `0.20 * min(1.0, voice_confidence)` |
| `gaze` | `gaze_score is not None and gaze_confidence > 0` | `clamp(gaze_score, 0, 100)` (`GazeTracker`) | `0.25 * min(1.0, gaze_confidence)` |
| `task_performance` | `task_accuracy is not None` | `clamp(task_accuracy, 0, 100)` (last 10 attempts) | `0.15` |
| `response_behavior` | `response_time_score is not None` | `round(max(0, min(100, 100 - |ratio - 1.0| * 30)))` | `0.05` |
| `interaction` | `interaction_score is not None` | `100 * max(0, 1 - age_s / 120.0)` | `0.05` |

- **Representation**: Continuous integer `0..100` (`state["attention"]`) and binary category (`state["engagement"] = "engaged" if score >= 50 else "disengaged"`).
- **Missing Signals**: Omitted from $\mathcal{A}$ and remaining weights renormalized; returns `(None, [])` if $\sum w_i \le 0$.

---

## 2. Signal Acquisition, Decay & Persistence
- **Facial & Gaze (`backend/camera.py`)**: Updated every `FRAME_SKIP = 2` frames. When no face is detected, previous `emotion_buffer` (`SMOOTH_WINDOW = 3`) and `last_conf` remain cached in `state`. `GazeTracker` (`backend/gaze_tracker.py`) uses MediaPipe iris horizontal offset (`deviation=0 -> 100`, `deviation >= 0.35 -> 0`); returns `None` if MediaPipe or landmarks are unavailable.
- **Vocal (`backend/app.py:238-375`)**: Event-driven on `POST /api/voice-emotion`. In `camera.py:269-270`, `voice_confidence` is zeroed if `voice_observed_at` is `None` or older than `30` seconds.
- **Interaction (`backend/app.py:1121-1147`)**: `submit_question_answer()` sets `task_accuracy` (rolling 10-attempt % correct), `response_time_score`, and `interaction_score = 100`. In `camera.py:274-282`, `interaction_score` decays linearly to `0` over `120` seconds.
- **Session Isolation**: **Not isolated.** `backend/camera.py:57` uses a single module-level global `state` dictionary shared across concurrent requests.
- **Persistence**: `LearningSession.average_attention` is persisted in SQLite on `/stop_camera`; `EmotionLog` stores face/voice/fused emotions.
- **Independent Training Status**: **Never trained.** `model/engagement_model.joblib` does not exist; `tools/train_engagement_model.py` has no labeled dataset in the repository.

---

## 3. Data Flow to Adaptive Learning & Circular Dependencies

1. **BKT (`backend/question_engine.py:133-186`)**: `update_bkt(child_id, topic, is_correct)` depends **only** on correctness and topic (`p_know, p_transit, p_slip, p_guess`). Emotion, gaze, and engagement do **not** alter BKT mastery.
2. **Thompson Sampling Reward (`backend/question_engine.py:191-216`)**:
   - `calculate_reward()` initializes `reward = 1.0 if is_correct else 0.0`, then adds `+0.2` (`attention >= 70`), `+0.1` (`emotion == "Happy"`), and `+0.1` (`response_time_ms < estimated_time_s * 1000`) only when `is_correct` is `True`, clamping to `[0.0, 1.0]`.
   - **Finding**: Because `reward` already starts at `1.0` when `is_correct` is `True`, clamping to `[0.0, 1.0]` makes all three bonuses **mathematically saturated (effective no-op)**.
3. **Question & Difficulty Selection (`question_engine.py:241-290`, `camera.py:301-332`)**:
   - `select_next_question()` multiplies bandit arm weights by `EMOTION_TOPIC_WEIGHTS` and `att_weight` (`attention < 40` boosts `Colours` `1.5x` and penalizes others `0.7x`; `attention >= 75` boosts `Shapes`/`Social Recognition` `1.2x`).
   - `camera.py:301-332` sets `state["difficulty"] = "Easy"` whenever `smoothed` facial emotion is `Sad` or `Angry`, or `attention < 40`.
4. **Circular Dependency Identified**:
   - `submit_question_answer()` feeds `task_accuracy` (from `is_correct`) into `engagement_score()` -> updates `state["attention"]` -> `select_next_question()` uses `attention` to weight topic/difficulty selection and passes `attention` into `calculate_reward()` on the next attempt.
5. **ASD-Specific Behavioral Risks in Current Heuristic**:
   - `ATTENTION_MAP` assigns `Sad=35` and `Angry=10` (`50` threshold -> `"disengaged"`), `GazeTracker` penalizes averted gaze (`score=0`), and `camera.py` forces `Easy` difficulty on `Sad`/`Angry` expressions — directly violating non-penalization of atypical expression or gaze.
