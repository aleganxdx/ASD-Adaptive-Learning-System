# Experiment K: Adaptive Learning Architecture Audit (Phase K0)

## 1. Bayesian Knowledge Tracing (`backend/question_engine.py:133-186`)
- **Initial Parameters (`ChildMastery`)**: `p_know (L0) = 0.1`, `p_transit (T) = 0.1`, `p_slip (S) = 0.1`, `p_guess (G) = 0.25`.
- **Forgetting**: Not implemented (`0.0`).
- **Equations (`update_bkt`)**:
  - Correct posterior: $P(L|1) = \frac{L(1-S)}{L(1-S) + (1-L)G}$
  - Incorrect posterior: $P(L|0) = \frac{LS}{LS + (1-L)(1-G)}$
  - Learning transition: $L_{\text{next}} = P(L|\text{obs}) + (1 - P(L|\text{obs}))T$
- **Storage & Persistence**: Stored per `(child_id, topic)` in SQLite `child_mastery` table (`total_attempts`, `correct_count`, `p_know`); persists across sessions. Cold-start initializes `p_know = 0.1`.
- **Mastery Thresholds (`select_next_question`)**: `p_know < 0.35 -> Easy (1)`, `0.35 <= p_know < 0.65 -> Medium (2)`, `p_know >= 0.65 -> Hard (3)`.

---

## 2. Thompson Sampling (`backend/question_engine.py:241-390`, `backend/bandit_policies.py:40-46`)
- **Arm Definition**: Topic-level arms (`TOPICS = ["Colours", "Shapes", "Social Recognition"]`).
- **Beta Parameters**: `alpha = reward_sum + 1.0`, `beta = max(1.0, count - reward_sum + 1.0)` (uniform `Beta(1, 1)` cold-start prior).
- **Sampling & Contextual Weighting**: `rng.betavariate(alpha, beta) * (emo_weight * att_weight)` where `emo_weight = EMOTION_TOPIC_WEIGHTS[emotion][topic]` and `att_weight` adjusts by `attention < 40` vs `attention >= 75`.
- **Difficulty Selection**: Weighted random choice around `target_difficulty` (`2.0x` for target, `0.5x` others) multiplied by `EMOTION_DIFFICULTY_BIAS[emotion][d]` (e.g., `Angry` biases `Easy=1.5`, `Hard=0.1`).
- **Repetition & Pool Exhaustion**: Excludes session `served_question_ids`, `current_question_id`, and last 5 DB `QuestionAttempt`s; falls back across difficulty -> alternate topic -> clearing `served_question_ids`.
- **Persistence**: Derived dynamically from `QuestionAttempt` rows (`count`, `sum(reward)`) per `child_id` and `topic`.

---

## 3. Reward Saturation & Emotion/Engagement Dependencies (`question_engine.py:191-216`)
- `calculate_reward(is_correct, attention, emotion, response_time_ms, estimated_time_s)`:
  - Initializes `reward = 1.0 if is_correct else 0.0`.
  - When `is_correct` is `True`, adds `+0.2` (`attention >= 70`), `+0.1` (`emotion == "Happy"`), `+0.1` (`0 < response_time_ms < estimated_time_s * 1000`), then clamps `max(0.0, min(1.0, reward))`.
  - **Verified Defect**: Positive bonuses only run when `is_correct == True`, where `reward` is already `1.0`, so clipping makes all bonuses **100% redundant (reward is always `1.0` for correct, `0.0` for incorrect)**. Incorrect answers never receive positive bonuses.
- **Feedback Dependency**: `submit_question_answer()` updates `task_accuracy` -> `engagement_score()` -> `state["attention"]` -> `select_next_question()` uses `attention` and `emotion` to bias topic & difficulty. BKT (`update_bkt`) remains independent of emotion and engagement.
