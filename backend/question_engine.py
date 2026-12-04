"""
question_engine.py — Adaptive Question System
================================================
Provides:
  - Question, QuestionAttempt, ChildMastery SQLAlchemy models
  - 90 question bank (Colours, Shapes, Social Recognition)
  - Bayesian Knowledge Tracing (BKT) mastery update
  - Thompson Sampling using database rewards for adaptive question selection
  - Reward calculation based on correctness, attention, emotion, speed
"""

import random
import json
from datetime import datetime

try:
    from .bandit_policies import choose_arm
    from .config import BANDIT_EPSILON, BANDIT_POLICY, BANDIT_UCB_C
except ImportError:  # Supports the project's existing direct-module imports.
    from bandit_policies import choose_arm
    from config import BANDIT_EPSILON, BANDIT_POLICY, BANDIT_UCB_C

# Populated by init_question_engine() from app.py
db = None

# ── Models ─────────────────────────────────────────────────────────────────────

Question = None
QuestionAttempt = None
ChildMastery = None


def _build_models():
    """Build SQLAlchemy models after db is injected."""
    global Question, QuestionAttempt, ChildMastery

    class QuestionModel(db.Model):
        __tablename__ = "questions"
        question_id       = db.Column(db.String(50), primary_key=True)
        topic             = db.Column(db.String(50), nullable=False)   # Colours, Shapes, Social Recognition
        difficulty        = db.Column(db.Integer, nullable=False)      # 1 = Easy, 2 = Medium, 3 = Hard
        question_type     = db.Column(db.String(50), nullable=False)   # e.g., multiple_choice, etc.
        question_text     = db.Column(db.String(500), nullable=False)
        options           = db.Column(db.Text, nullable=False)         # JSON string: ["opt1","opt2",...]
        correct_answer    = db.Column(db.String(200), nullable=False)
        sensory_load      = db.Column(db.String(20), default="low")    # low, medium, high
        estimated_time    = db.Column(db.Integer, default=10)          # in seconds
        emoji             = db.Column(db.String(10), default="❓")
        created_at        = db.Column(db.DateTime, default=datetime.utcnow)

        def to_dict(self):
            return {
                "question_id":    self.question_id,
                "topic":          self.topic,
                "difficulty":     self.difficulty,
                "question_type":  self.question_type,
                "question_text":  self.question_text,
                "options":        json.loads(self.options),
                "correct_answer": self.correct_answer,
                "sensory_load":   self.sensory_load,
                "estimated_time": self.estimated_time,
                "emoji":          self.emoji,
            }

    class QuestionAttemptModel(db.Model):
        __tablename__ = "question_attempts"
        attempt_id      = db.Column(db.Integer, primary_key=True)
        child_id        = db.Column(db.String(20), nullable=False)
        question_id     = db.Column(db.String(50), db.ForeignKey("questions.question_id"), nullable=False)
        selected_answer = db.Column(db.String(200), nullable=False)
        is_correct      = db.Column(db.Boolean, nullable=False)
        response_time   = db.Column(db.Integer, default=0)            # response time in ms
        reward          = db.Column(db.Float, default=0.0)
        timestamp       = db.Column(db.DateTime, default=datetime.utcnow)

    class ChildMasteryModel(db.Model):
        __tablename__ = "child_mastery"
        id             = db.Column(db.Integer, primary_key=True)
        child_id       = db.Column(db.String(20), nullable=False)
        topic          = db.Column(db.String(50), nullable=False)
        p_know         = db.Column(db.Float, default=0.1)    # P(L_n) — probability of mastery
        p_transit      = db.Column(db.Float, default=0.1)    # P(T) — probability of learning
        p_slip         = db.Column(db.Float, default=0.1)    # P(S) — probability of slip
        p_guess        = db.Column(db.Float, default=0.25)   # P(G) — probability of guess
        total_attempts = db.Column(db.Integer, default=0)
        correct_count  = db.Column(db.Integer, default=0)
        updated_at     = db.Column(db.DateTime, default=datetime.utcnow)

        def to_dict(self):
            return {
                "child_id":       self.child_id,
                "topic":          self.topic,
                "p_know":         round(self.p_know, 4),
                "mastery_pct":    round(self.p_know * 100, 1),
                "total_attempts": self.total_attempts,
                "correct_count":  self.correct_count,
                "accuracy":       round(self.correct_count / self.total_attempts * 100, 1) if self.total_attempts > 0 else 0,
            }

    Question = QuestionModel
    QuestionAttempt = QuestionAttemptModel
    ChildMastery = ChildMasteryModel


def init_question_engine(_db):
    """Called from app.py after db is ready."""
    global db
    db = _db
    
    # Check if existing questions table schema is old (uses integer primary key 'id' instead of 'question_id')
    try:
        from flask import current_app
        if current_app:
            from sqlalchemy import inspect
            inspector = inspect(_db.engine)
            if "questions" in inspector.get_table_names():
                columns = [c["name"] for c in inspector.get_columns("questions")]
                if "question_id" not in columns:
                    print("[INFO] Old database schema detected. Dropping old tables to recreate...")
                    with _db.engine.begin() as conn:
                        conn.execute(_db.text("DROP TABLE IF EXISTS question_attempts"))
                        conn.execute(_db.text("DROP TABLE IF EXISTS questions"))
                    print("[INFO] Dropped old database tables successfully.")
    except Exception:
        pass

    if Question is None:
        _build_models()


# ── BKT Update ─────────────────────────────────────────────────────────────────

def update_bkt(child_id, topic, is_correct):
    """
    Update Bayesian Knowledge Tracing for a child on a topic.

    Standard BKT equations:
      P(L_n | correct) = P(L_n-1) * (1 - P(S)) / P(correct)
      P(L_n | incorrect) = P(L_n-1) * P(S) / P(incorrect)
      P(L_n) = P(posterior) + (1 - P(posterior)) * P(T)

    Returns the updated ChildMastery record.
    """
    mastery = ChildMastery.query.filter_by(child_id=child_id, topic=topic).first()
    if not mastery:
        mastery = ChildMastery(child_id=child_id, topic=topic, p_know=0.1, p_transit=0.1, p_slip=0.1, p_guess=0.25, total_attempts=0, correct_count=0)
        db.session.add(mastery)

    p_l = mastery.p_know if mastery.p_know is not None else 0.1
    p_t = mastery.p_transit if mastery.p_transit is not None else 0.1
    p_s = mastery.p_slip if mastery.p_slip is not None else 0.1
    p_g = mastery.p_guess if mastery.p_guess is not None else 0.25

    if is_correct:
        # P(correct) = P(L)*(1-P(S)) + (1-P(L))*P(G)
        p_correct = p_l * (1 - p_s) + (1 - p_l) * p_g
        if p_correct > 0:
            p_l_posterior = (p_l * (1 - p_s)) / p_correct
        else:
            p_l_posterior = p_l
    else:
        # P(incorrect) = P(L)*P(S) + (1-P(L))*(1-P(G))
        p_incorrect = p_l * p_s + (1 - p_l) * (1 - p_g)
        if p_incorrect > 0:
            p_l_posterior = (p_l * p_s) / p_incorrect
        else:
            p_l_posterior = p_l

    # Apply transit: P(L_n) = P(posterior) + (1 - P(posterior)) * P(T)
    p_l_new = p_l_posterior + (1 - p_l_posterior) * p_t

    # Clamp to [0.01, 0.99]
    mastery.p_know = max(0.01, min(0.99, p_l_new))
    
    if mastery.total_attempts is None:
        mastery.total_attempts = 0
    if mastery.correct_count is None:
        mastery.correct_count = 0
        
    mastery.total_attempts += 1
    if is_correct:
        mastery.correct_count += 1
    mastery.updated_at = datetime.utcnow()

    db.session.commit()
    return mastery


# ── Reward Calculation ─────────────────────────────────────────────────────────

def calculate_reward(is_correct, attention, emotion, response_time_ms, estimated_time_s):
    """
    Calculate a reward signal in [0, 1] for the contextual bandit.

    Components:
      - Base: 1.0 if correct, 0.0 if incorrect
      - Attention bonus: +0.2 if attention >= 70
      - Emotion bonus: +0.1 if Happy
      - Speed bonus: +0.1 if response under estimated time
    """
    reward = 1.0 if is_correct else 0.0

    if is_correct:
        # Attention bonus
        if attention >= 70:
            reward += 0.2
        # Emotion bonus
        if emotion == "Happy":
            reward += 0.1
        # Speed bonus
        estimated_ms = estimated_time_s * 1000
        if response_time_ms > 0 and response_time_ms < estimated_ms:
            reward += 0.1

    # Clamp
    return max(0.0, min(1.0, reward))


def calculate_experimental_reward(is_correct):
    """Binary academic correctness reward (Phase K8: independent of emotion/gaze/speed)."""
    return 1.0 if bool(is_correct) else 0.0


def select_next_question_experimental(
    child_id,
    current_question_id=None,
    served_question_ids=None,
    mastery_threshold_easy=0.40,
    mastery_threshold_medium=0.75,
    rng=None,
):
    """Two-stage mastery-constrained Thompson Sampling (Phase K9).

    Stage 1: Academic eligibility & mastery-based difficulty (no emotion/gaze penalties).
    Stage 2: Beta-Bernoulli Thompson Sampling among eligible topics.
    """
    rng = rng or random
    topic_stats = {}
    mastery_map = {}
    for topic in TOPICS:
        m = ChildMastery.query.filter_by(child_id=child_id, topic=topic).first()
        mastery_map[topic] = m.p_know if m else 0.1
        stats = db.session.query(
            db.func.count(QuestionAttempt.attempt_id),
            db.func.sum(QuestionAttempt.reward),
        ).join(Question, QuestionAttempt.question_id == Question.question_id).filter(
            QuestionAttempt.child_id == child_id,
            Question.topic == topic,
        ).first()
        topic_stats[topic] = (stats[0] or 0, float(stats[1] or 0.0))

    unmastered = [t for t in TOPICS if mastery_map[t] < 0.85]
    eligible_topics = unmastered or TOPICS
    eligible_stats = {t: topic_stats[t] for t in eligible_topics}
    selected_topic = choose_arm("thompson", eligible_stats, rng=rng)

    p_know = mastery_map[selected_topic]
    if p_know < mastery_threshold_easy:
        target_diff = 1
    elif p_know < mastery_threshold_medium:
        target_diff = 2
    else:
        target_diff = 3

    if served_question_ids is None:
        served_question_ids = []
    exclude_set = set(served_question_ids)
    if current_question_id:
        exclude_set.add(current_question_id)
    recent = [
        a.question_id
        for a in QuestionAttempt.query.filter_by(child_id=child_id)
        .order_by(QuestionAttempt.timestamp.desc())
        .limit(5)
        .all()
    ]
    exclude_set.update(recent)
    excl = list(exclude_set)

    q_list = Question.query.filter(
        Question.topic == selected_topic,
        Question.difficulty == target_diff,
        ~Question.question_id.in_(excl) if excl else True,
    ).all()
    if not q_list:
        q_list = Question.query.filter(
            Question.topic == selected_topic,
            ~Question.question_id.in_(excl) if excl else True,
        ).all()
    if not q_list:
        for alt in eligible_topics:
            if alt == selected_topic:
                continue
            q_list = Question.query.filter(
                Question.topic == alt,
                ~Question.question_id.in_(excl) if excl else True,
            ).all()
            if q_list:
                selected_topic = alt
                break
    if not q_list:
        served_question_ids.clear()
        q_list = Question.query.filter(Question.topic == selected_topic).all()
    if not q_list:
        q_list = Question.query.all()
    if not q_list:
        return None
    chosen = rng.choice(q_list)
    served_question_ids.append(chosen.question_id)
    return chosen


# ── Thompson Sampling Question Selector ────────────────────────────────────────

TOPICS = ["Colours", "Shapes", "Social Recognition"]

# Emotion → topic suitability weights (higher = more suitable)
EMOTION_TOPIC_WEIGHTS = {
    "Happy":   {"Colours": 1.0, "Shapes": 1.2, "Social Recognition": 1.3},
    "Neutral": {"Colours": 1.0, "Shapes": 1.0, "Social Recognition": 1.0},
    "Sad":     {"Colours": 1.3, "Shapes": 0.8, "Social Recognition": 0.6},
    "Angry":   {"Colours": 1.0, "Shapes": 0.5, "Social Recognition": 0.3},
}

# Emotion → preferred difficulty weights
# 1 = Easy, 2 = Medium, 3 = Hard
EMOTION_DIFFICULTY_BIAS = {
    "Happy":   {1: 0.7, 2: 1.2, 3: 1.3},
    "Neutral": {1: 1.0, 2: 1.0, 3: 0.8},
    "Sad":     {1: 1.4, 2: 0.8, 3: 0.3},
    "Angry":   {1: 1.5, 2: 0.5, 3: 0.1},
}


def select_next_question(child_id, emotion="Neutral", attention=50, current_question_id=None, served_question_ids=None, policy=None):
    """
    Use the configured bandit policy + emotion/attention weighting to choose
    the next question for a child, avoiding repetition. Thompson Sampling is
    the default; pass ``policy`` or set BANDIT_POLICY to compare alternatives.
    """
    emotion = emotion if emotion in EMOTION_TOPIC_WEIGHTS else "Neutral"

    # Step 1: collect per-topic reward observations for the chosen policy.
    topic_stats = {}
    topic_weights = {}
    mastery_map = {}
    for topic in TOPICS:
        m = ChildMastery.query.filter_by(child_id=child_id, topic=topic).first()
        if m:
            mastery_map[topic] = m.p_know
        else:
            mastery_map[topic] = 0.1

        # Query stats from question_attempts
        stats = db.session.query(
            db.func.count(QuestionAttempt.attempt_id),
            db.func.sum(QuestionAttempt.reward)
        ).join(Question, QuestionAttempt.question_id == Question.question_id).filter(
            QuestionAttempt.child_id == child_id,
            Question.topic == topic
        ).first()

        total_attempts = stats[0] or 0
        sum_reward = stats[1] or 0.0

        # Emotion and attention remain contextual suitability multipliers.
        emo_weight = EMOTION_TOPIC_WEIGHTS.get(emotion, {}).get(topic, 1.0)
        att_weight = 1.0
        if attention < 40:
            att_weight = 1.5 if topic == "Colours" else 0.7
        elif attention >= 75:
            att_weight = 1.2 if topic in ("Shapes", "Social Recognition") else 0.9

        topic_stats[topic] = (total_attempts, float(sum_reward))
        topic_weights[topic] = emo_weight * att_weight

    selected_topic = choose_arm(
        policy or BANDIT_POLICY,
        topic_stats,
        weights=topic_weights,
        epsilon=BANDIT_EPSILON,
        ucb_c=BANDIT_UCB_C,
    )

    # Step 4: Choose difficulty based on mastery
    p_know = mastery_map.get(selected_topic, 0.1)
    if p_know < 0.35:
        target_difficulty = 1  # Easy
    elif p_know < 0.65:
        target_difficulty = 2  # Medium
    else:
        target_difficulty = 3  # Hard

    # Apply emotion bias to difficulty
    diff_weights = EMOTION_DIFFICULTY_BIAS.get(emotion, {})
    diff_candidates = [1, 2, 3]
    weighted = [(d, diff_weights.get(d, 1.0) * (2.0 if d == target_difficulty else 0.5)) for d in diff_candidates]
    total_w = sum(w for _, w in weighted)
    roll = random.random() * total_w
    cumulative = 0
    final_difficulty = target_difficulty
    for d, w in weighted:
        cumulative += w
        if roll <= cumulative:
            final_difficulty = d
            break

    # Step 5: Avoid recently answered and already served questions
    if served_question_ids is None:
        served_question_ids = []

    # Build the exclusion set (session-served + current + recent database attempts)
    exclude_set = set(served_question_ids)
    if current_question_id:
        exclude_set.add(current_question_id)

    recent_db_attempts = [a.question_id for a in
                          QuestionAttempt.query.filter_by(child_id=child_id)
                          .order_by(QuestionAttempt.timestamp.desc())
                          .limit(5).all()]
    for q_id in recent_db_attempts:
        exclude_set.add(q_id)

    exclude_list = list(exclude_set)

    # Calculate Candidate Question Count (all questions NOT in exclude_set)
    total_questions = Question.query.count()
    candidates_count = Question.query.filter(
        ~Question.question_id.in_(exclude_list) if exclude_list else True
    ).count()

    # Try exact match first (topic + difficulty)
    q = Question.query.filter(
        Question.topic == selected_topic,
        Question.difficulty == final_difficulty,
        ~Question.question_id.in_(exclude_list) if exclude_list else True
    ).all()

    if not q:
        # Fallback 1a: any difficulty for this topic
        q = Question.query.filter(
            Question.topic == selected_topic,
            ~Question.question_id.in_(exclude_list) if exclude_list else True
        ).all()

    if not q:
        # Fallback 1b: move to another topic
        for alt_topic in TOPICS:
            if alt_topic == selected_topic:
                continue
            q = Question.query.filter(
                Question.topic == alt_topic,
                ~Question.question_id.in_(exclude_list) if exclude_list else True
            ).all()
            if q:
                selected_topic = alt_topic  # update for logs
                break

    if not q:
        # Fallback 2: Reset the question pool (exhausted)
        print("[INFO] Candidate question pool exhausted. Resetting served list.")
        served_question_ids.clear()
        
        # Recalculate candidates with cleared served list (exclude only current and recent db if possible)
        reset_exclude_set = set()
        if current_question_id:
            reset_exclude_set.add(current_question_id)
        for q_id in recent_db_attempts:
            reset_exclude_set.add(q_id)
        reset_exclude_list = list(reset_exclude_set)

        # Retry search on reset pool
        q = Question.query.filter(
            Question.topic == selected_topic,
            Question.difficulty == final_difficulty,
            ~Question.question_id.in_(reset_exclude_list) if reset_exclude_list else True
        ).all()
        if not q:
            q = Question.query.filter(
                Question.topic == selected_topic,
                ~Question.question_id.in_(reset_exclude_list) if reset_exclude_list else True
            ).all()
        if not q:
            # Last resort fallback: any question except current
            q = Question.query.filter(
                Question.question_id != current_question_id if current_question_id else True
            ).all()
        if not q:
            # Ultimate fallback: any question at all
            q = Question.query.all()

        # Recalculate candidates count for print logs
        candidates_count = len(q)

    if not q:
        return None

    chosen = random.choice(q)

    # Print debug logs in the requested format
    print(f"Current: {current_question_id or 'None'}")
    print("Served:")
    print(served_question_ids)
    print(f"Candidates Remaining: {candidates_count}")
    print("Selected:")
    print(chosen.question_id)

    return chosen


# ── Question Bank Seed Data ────────────────────────────────────────────────────

QUESTION_BANK = [
    # ═══════════════════════════════════════════════
    # COLOURS — Easy (10)
    # ═══════════════════════════════════════════════
    {"question_id": "colours_easy_001", "topic": "Colours", "difficulty": 1, "emoji": "🔴",
     "question_text": "What colour is this? 🔴", "question_type": "colour_identification",
     "options": ["Red", "Blue", "Green", "Yellow"], "correct_answer": "Red",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "colours_easy_002", "topic": "Colours", "difficulty": 1, "emoji": "🔵",
     "question_text": "What colour is this? 🔵", "question_type": "colour_identification",
     "options": ["Green", "Yellow", "Blue", "Red"], "correct_answer": "Blue",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "colours_easy_003", "topic": "Colours", "difficulty": 1, "emoji": "🟢",
     "question_text": "What colour is this? 🟢", "question_type": "colour_identification",
     "options": ["Yellow", "Green", "Red", "Blue"], "correct_answer": "Green",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "colours_easy_004", "topic": "Colours", "difficulty": 1, "emoji": "🟡",
     "question_text": "What colour is this? 🟡", "question_type": "colour_identification",
     "options": ["Blue", "Red", "Yellow", "Green"], "correct_answer": "Yellow",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "colours_easy_005", "topic": "Colours", "difficulty": 1, "emoji": "🟠",
     "question_text": "What colour is this? 🟠", "question_type": "colour_identification",
     "options": ["Orange", "Purple", "Pink", "Brown"], "correct_answer": "Orange",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "colours_easy_006", "topic": "Colours", "difficulty": 1, "emoji": "🟣",
     "question_text": "What colour is this? 🟣", "question_type": "colour_identification",
     "options": ["Black", "White", "Orange", "Purple"], "correct_answer": "Purple",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "colours_easy_007", "topic": "Colours", "difficulty": 1, "emoji": "☀️",
     "question_text": "What colour is the sky on a sunny day? ☀️", "question_type": "multiple_choice",
     "options": ["Blue", "Green", "Purple", "Red"], "correct_answer": "Blue",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "colours_easy_008", "topic": "Colours", "difficulty": 1, "emoji": "🌱",
     "question_text": "Which colour matches the green grass? 🌱", "question_type": "multiple_choice",
     "options": ["Green", "Orange", "Yellow", "Pink"], "correct_answer": "Green",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "colours_easy_009", "topic": "Colours", "difficulty": 1, "emoji": "⚫",
     "question_text": "What colour is this? ⚫", "question_type": "colour_identification",
     "options": ["White", "Gray", "Black", "Brown"], "correct_answer": "Black",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "colours_easy_010", "topic": "Colours", "difficulty": 1, "emoji": "⚪",
     "question_text": "What colour is this? ⚪", "question_type": "colour_identification",
     "options": ["Black", "White", "Gray", "Red"], "correct_answer": "White",
     "sensory_load": "low", "estimated_time": 10},

    # COLOURS — Medium (10)
    {"question_id": "colours_medium_001", "topic": "Colours", "difficulty": 2, "emoji": "🍓",
     "question_text": "What colour is a ripe red strawberry? 🍓", "question_type": "multiple_choice",
     "options": ["Blue", "Green", "Red", "Yellow"], "correct_answer": "Red",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "colours_medium_002", "topic": "Colours", "difficulty": 2, "emoji": "🍌",
     "question_text": "What colour is a yellow banana? 🍌", "question_type": "multiple_choice",
     "options": ["Green", "Yellow", "Orange", "Pink"], "correct_answer": "Yellow",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "colours_medium_003", "topic": "Colours", "difficulty": 2, "emoji": "🥦",
     "question_text": "Match the colour to this object: Broccoli 🥦", "question_type": "match_colour_to_object",
     "options": ["Red", "Blue", "Green", "Yellow"], "correct_answer": "Green",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "colours_medium_004", "topic": "Colours", "difficulty": 2, "emoji": "🥕",
     "question_text": "Match the colour to this object: Carrot 🥕", "question_type": "match_colour_to_object",
     "options": ["Green", "Orange", "Purple", "Pink"], "correct_answer": "Orange",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "colours_medium_005", "topic": "Colours", "difficulty": 2, "emoji": "🍇",
     "question_text": "Match the colour to this object: Grape 🍇", "question_type": "match_colour_to_object",
     "options": ["Purple", "Yellow", "Blue", "Brown"], "correct_answer": "Purple",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "colours_medium_006", "topic": "Colours", "difficulty": 2, "emoji": "☀️",
     "question_text": "Which of these objects is typically yellow?", "question_type": "match_colour_to_object",
     "options": ["The Sun ☀️", "A Leaf 🍃", "An Apple 🍎", "The Ocean 🌊"], "correct_answer": "The Sun ☀️",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "colours_medium_007", "topic": "Colours", "difficulty": 2, "emoji": "🚒",
     "question_text": "Which of these objects is typically red?", "question_type": "match_colour_to_object",
     "options": ["A Banana 🍌", "A Firetruck 🚒", "Grass 🌿", "A Cloud ☁️"], "correct_answer": "A Firetruck 🚒",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "colours_medium_008", "topic": "Colours", "difficulty": 2, "emoji": "🫐",
     "question_text": "Which of these objects is typically blue?", "question_type": "match_colour_to_object",
     "options": ["Blueberries 🫐", "A Lemon 🍋", "A Frog 🐸", "A Carrot 🥕"], "correct_answer": "Blueberries 🫐",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "colours_medium_009", "topic": "Colours", "difficulty": 2, "emoji": "🎨",
     "question_text": "What colour do you get when you mix Red and Yellow? 🎨", "question_type": "multiple_choice",
     "options": ["Purple", "Orange", "Green", "Brown"], "correct_answer": "Orange",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "colours_medium_010", "topic": "Colours", "difficulty": 2, "emoji": "🎨",
     "question_text": "What colour do you get when you mix Blue and Yellow? 🎨", "question_type": "multiple_choice",
     "options": ["Green", "Purple", "Orange", "Pink"], "correct_answer": "Green",
     "sensory_load": "medium", "estimated_time": 15},

    # COLOURS — Hard (10)
    {"question_id": "colours_hard_001", "topic": "Colours", "difficulty": 3, "emoji": "🎨",
     "question_text": "What colour do you get when you mix Red and Blue? 🎨", "question_type": "multiple_choice",
     "options": ["Green", "Orange", "Purple", "Brown"], "correct_answer": "Purple",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "colours_hard_002", "topic": "Colours", "difficulty": 3, "emoji": "🌅",
     "question_text": "Which of the following is NOT a primary colour? 🌅", "question_type": "multiple_choice",
     "options": ["Red", "Blue", "Green", "Yellow"], "correct_answer": "Green",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "colours_hard_003", "topic": "Colours", "difficulty": 3, "emoji": "🎨",
     "question_text": "If you mix Red and White, what colour do you get? 🎨", "question_type": "multiple_choice",
     "options": ["Pink", "Orange", "Purple", "Gray"], "correct_answer": "Pink",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "colours_hard_004", "topic": "Colours", "difficulty": 3, "emoji": "🎨",
     "question_text": "If you mix Black and White, what colour do you get? 🎨", "question_type": "multiple_choice",
     "options": ["Gray", "Brown", "Purple", "Blue"], "correct_answer": "Gray",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "colours_hard_005", "topic": "Colours", "difficulty": 3, "emoji": "🌊",
     "question_text": "Which of these is a cool colour that represents the water or sky?", "question_type": "multiple_choice",
     "options": ["Red", "Orange", "Blue", "Yellow"], "correct_answer": "Blue",
     "sensory_load": "medium", "estimated_time": 20},

    {"question_id": "colours_hard_006", "topic": "Colours", "difficulty": 3, "emoji": "🔥",
     "question_text": "Which of these is a warm colour that represents fire or the sun?", "question_type": "multiple_choice",
     "options": ["Blue", "Purple", "Red", "Green"], "correct_answer": "Red",
     "sensory_load": "medium", "estimated_time": 20},

    {"question_id": "colours_hard_007", "topic": "Colours", "difficulty": 3, "emoji": "🦩",
     "question_text": "What colour is a flamingo? 🦩", "question_type": "multiple_choice",
     "options": ["Blue", "Green", "Pink", "Yellow"], "correct_answer": "Pink",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "colours_hard_008", "topic": "Colours", "difficulty": 3, "emoji": "🎨",
     "question_text": "What colour do you get when you mix Red, Yellow, and Blue together? 🎨", "question_type": "multiple_choice",
     "options": ["Pink", "Brown", "Purple", "White"], "correct_answer": "Brown",
     "sensory_load": "medium", "estimated_time": 20},

    {"question_id": "colours_hard_009", "topic": "Colours", "difficulty": 3, "emoji": "🎨",
     "question_text": "What are the three secondary colours? 🎨", "question_type": "multiple_choice",
     "options": ["Red, Yellow, Blue", "Orange, Green, Purple", "Pink, White, Black", "Brown, Gray, Gold"], "correct_answer": "Orange, Green, Purple",
     "sensory_load": "high", "estimated_time": 20},

    {"question_id": "colours_hard_010", "topic": "Colours", "difficulty": 3, "emoji": "🚦",
     "question_text": "Which colour represents caution on a traffic light? 🚦", "question_type": "multiple_choice",
     "options": ["Red", "Green", "Yellow", "Blue"], "correct_answer": "Yellow",
     "sensory_load": "medium", "estimated_time": 15},

    # ═══════════════════════════════════════════════
    # SHAPES — Easy (10)
    # ═══════════════════════════════════════════════
    {"question_id": "shapes_easy_001", "topic": "Shapes", "difficulty": 1, "emoji": "⚽",
     "question_text": "What shape is a ball? ⚽", "question_type": "shape_identification",
     "options": ["Circle", "Square", "Triangle", "Star"], "correct_answer": "Circle",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "shapes_easy_002", "topic": "Shapes", "difficulty": 1, "emoji": "⬛",
     "question_text": "What shape has 4 equal sides? ⬛", "question_type": "shape_identification",
     "options": ["Circle", "Square", "Triangle", "Star"], "correct_answer": "Square",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "shapes_easy_003", "topic": "Shapes", "difficulty": 1, "emoji": "🔺",
     "question_text": "What shape has 3 sides? 🔺", "question_type": "shape_identification",
     "options": ["Square", "Triangle", "Circle", "Oval"], "correct_answer": "Triangle",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "shapes_easy_004", "topic": "Shapes", "difficulty": 1, "emoji": "⭐",
     "question_text": "What shape is a star? ⭐", "question_type": "shape_identification",
     "options": ["Circle", "Heart", "Star", "Diamond"], "correct_answer": "Star",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "shapes_easy_005", "topic": "Shapes", "difficulty": 1, "emoji": "🔴",
     "question_text": "Match this shape to its name: Circle 🔴", "question_type": "shape_matching",
     "options": ["Triangle", "Square", "Circle", "Diamond"], "correct_answer": "Circle",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "shapes_easy_006", "topic": "Shapes", "difficulty": 1, "emoji": "⬜",
     "question_text": "Match this shape to its name: Square ⬜", "question_type": "shape_matching",
     "options": ["Circle", "Triangle", "Square", "Heart"], "correct_answer": "Square",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "shapes_easy_007", "topic": "Shapes", "difficulty": 1, "emoji": "🔺",
     "question_text": "Match this shape to its name: Triangle 🔺", "question_type": "shape_matching",
     "options": ["Circle", "Triangle", "Square", "Star"], "correct_answer": "Triangle",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "shapes_easy_008", "topic": "Shapes", "difficulty": 1, "emoji": "🪙",
     "question_text": "Select the shape that looks like a coin. 🪙", "question_type": "select_correct_shape",
     "options": ["Circle", "Square", "Triangle", "Heart"], "correct_answer": "Circle",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "shapes_easy_009", "topic": "Shapes", "difficulty": 1, "emoji": "🖼️",
     "question_text": "Select the shape that looks like a photo frame. 🖼️", "question_type": "select_correct_shape",
     "options": ["Triangle", "Circle", "Square", "Star"], "correct_answer": "Square",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "shapes_easy_010", "topic": "Shapes", "difficulty": 1, "emoji": "💛",
     "question_text": "What shape is this? 💛", "question_type": "shape_identification",
     "options": ["Square", "Heart", "Circle", "Triangle"], "correct_answer": "Heart",
     "sensory_load": "low", "estimated_time": 10},

    # SHAPES — Medium (10)
    {"question_id": "shapes_medium_001", "topic": "Shapes", "difficulty": 2, "emoji": "📏",
     "question_text": "How many sides does a rectangle have? █", "question_type": "multiple_choice",
     "options": ["3", "4", "5", "6"], "correct_answer": "4",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "shapes_medium_002", "topic": "Shapes", "difficulty": 2, "emoji": "🔷",
     "question_text": "What shape is a diamond? 🔷", "question_type": "shape_identification",
     "options": ["Circle", "Triangle", "Diamond", "Square"], "correct_answer": "Diamond",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "shapes_medium_003", "topic": "Shapes", "difficulty": 2, "emoji": "🛑",
     "question_text": "What shape is a stop sign? 🛑", "question_type": "shape_identification",
     "options": ["Circle", "Square", "Octagon", "Triangle"], "correct_answer": "Octagon",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "shapes_medium_004", "topic": "Shapes", "difficulty": 2, "emoji": "🥚",
     "question_text": "Select the shape that looks like an egg. 🥚", "question_type": "select_correct_shape",
     "options": ["Circle", "Oval", "Triangle", "Square"], "correct_answer": "Oval",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "shapes_medium_005", "topic": "Shapes", "difficulty": 2, "emoji": "🚪",
     "question_text": "Which shape has two long sides and two short sides? 🚪", "question_type": "select_correct_shape",
     "options": ["Square", "Triangle", "Circle", "Rectangle"], "correct_answer": "Rectangle",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "shapes_medium_006", "topic": "Shapes", "difficulty": 2, "emoji": "🍕",
     "question_text": "Select the shape that looks like a pizza slice. 🍕", "question_type": "select_correct_shape",
     "options": ["Circle", "Square", "Triangle", "Star"], "correct_answer": "Triangle",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "shapes_medium_007", "topic": "Shapes", "difficulty": 2, "emoji": "🔸",
     "question_text": "Match this shape to its name: Diamond 🔸", "question_type": "shape_matching",
     "options": ["Circle", "Diamond", "Triangle", "Square"], "correct_answer": "Diamond",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "shapes_medium_008", "topic": "Shapes", "difficulty": 2, "emoji": "🔺",
     "question_text": "How many corners does a triangle have? 🔺", "question_type": "multiple_choice",
     "options": ["3", "4", "5", "0"], "correct_answer": "3",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "shapes_medium_009", "topic": "Shapes", "difficulty": 2, "emoji": "🔴",
     "question_text": "Which of these shapes has NO corners? 🔴", "question_type": "multiple_choice",
     "options": ["Square", "Circle", "Triangle", "Rectangle"], "correct_answer": "Circle",
     "sensory_load": "low", "estimated_time": 12},

    {"question_id": "shapes_medium_010", "topic": "Shapes", "difficulty": 2, "emoji": "⬜",
     "question_text": "How many corners does a square have? ⬜", "question_type": "multiple_choice",
     "options": ["3", "4", "5", "6"], "correct_answer": "4",
     "sensory_load": "low", "estimated_time": 12},

    # SHAPES — Hard (10)
    {"question_id": "shapes_hard_001", "topic": "Shapes", "difficulty": 3, "emoji": "⬡",
     "question_text": "How many sides does a hexagon have? ⬡", "question_type": "multiple_choice",
     "options": ["4", "5", "6", "8"], "correct_answer": "6",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "shapes_hard_002", "topic": "Shapes", "difficulty": 3, "emoji": "⬠",
     "question_text": "How many sides does a pentagon have? ⬠", "question_type": "multiple_choice",
     "options": ["4", "5", "6", "7"], "correct_answer": "5",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "shapes_hard_003", "topic": "Shapes", "difficulty": 3, "emoji": "⬜",
     "question_text": "A shape with all sides the same length and 4 corners is called... ⬜", "question_type": "multiple_choice",
     "options": ["Rectangle", "Square", "Triangle", "Pentagon"], "correct_answer": "Square",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "shapes_hard_004", "topic": "Shapes", "difficulty": 3, "emoji": "🛑",
     "question_text": "How many sides does an octagon have? 🛑", "question_type": "multiple_choice",
     "options": ["5", "6", "8", "10"], "correct_answer": "8",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "shapes_hard_005", "topic": "Shapes", "difficulty": 3, "emoji": "🪐",
     "question_text": "Which shape looks like a stretched out circle? 🪐", "question_type": "select_correct_shape",
     "options": ["Circle", "Oval", "Rectangle", "Square"], "correct_answer": "Oval",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "shapes_hard_006", "topic": "Shapes", "difficulty": 3, "emoji": "🏀",
     "question_text": "What is a three-dimensional shape that looks like a ball called? 🏀", "question_type": "multiple_choice",
     "options": ["Cube", "Cylinder", "Sphere", "Cone"], "correct_answer": "Sphere",
     "sensory_load": "high", "estimated_time": 20},

    {"question_id": "shapes_hard_007", "topic": "Shapes", "difficulty": 3, "emoji": "🍦",
     "question_text": "What is a three-dimensional shape that looks like an ice cream cone called? 🍦", "question_type": "multiple_choice",
     "options": ["Sphere", "Cube", "Cone", "Pyramid"], "correct_answer": "Cone",
     "sensory_load": "high", "estimated_time": 20},

    {"question_id": "shapes_hard_008", "topic": "Shapes", "difficulty": 3, "emoji": "📦",
     "question_text": "What is a three-dimensional shape that looks like a box called? 📦", "question_type": "multiple_choice",
     "options": ["Sphere", "Cube", "Cone", "Cylinder"], "correct_answer": "Cube",
     "sensory_load": "high", "estimated_time": 20},

    {"question_id": "shapes_hard_009", "topic": "Shapes", "difficulty": 3, "emoji": "⬠",
     "question_text": "A shape with 5 corners is called a... ⬠", "question_type": "multiple_choice",
     "options": ["Square", "Pentagon", "Hexagon", "Octagon"], "correct_answer": "Pentagon",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "shapes_hard_010", "topic": "Shapes", "difficulty": 3, "emoji": "⬡",
     "question_text": "A shape with 6 corners is called a... ⬡", "question_type": "multiple_choice",
     "options": ["Pentagon", "Hexagon", "Octagon", "Triangle"], "correct_answer": "Hexagon",
     "sensory_load": "medium", "estimated_time": 18},

    # ═══════════════════════════════════════════════
    # SOCIAL RECOGNITION — Easy (10)
    # ═══════════════════════════════════════════════
    {"question_id": "social_easy_001", "topic": "Social Recognition", "difficulty": 1, "emoji": "😊",
     "question_text": "What face shows someone is happy? 😊", "question_type": "facial_expression_identification",
     "options": ["Smiling face 😊", "Frowning face 😢", "Surprised face 😮", "Angry face 😠"], "correct_answer": "Smiling face 😊",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "social_easy_002", "topic": "Social Recognition", "difficulty": 1, "emoji": "😢",
     "question_text": "What does a sad face look like? 😢", "question_type": "facial_expression_identification",
     "options": ["Smiling face 😊", "Tears and frown 😢", "Laughing face 😂", "Shouting face 😡"], "correct_answer": "Tears and frown 😢",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "social_easy_003", "topic": "Social Recognition", "difficulty": 1, "emoji": "😠",
     "question_text": "What does an angry face look like? 😠", "question_type": "facial_expression_identification",
     "options": ["Red face and frown 😠", "Big smile 😊", "Wide open mouth 😮", "Closed eyes 😴"], "correct_answer": "Red face and frown 😠",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "social_easy_004", "topic": "Social Recognition", "difficulty": 1, "emoji": "👋",
     "question_text": "What do you say when you first meet someone? 👋", "question_type": "social_situation",
     "options": ["Hello", "Goodbye", "Sorry", "Thank you"], "correct_answer": "Hello",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "social_easy_005", "topic": "Social Recognition", "difficulty": 1, "emoji": "🤝",
     "question_text": "When someone helps you, what do you say? 🤝", "question_type": "social_situation",
     "options": ["Thank you", "Sorry", "Goodbye", "No"], "correct_answer": "Thank you",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "social_easy_006", "topic": "Social Recognition", "difficulty": 1, "emoji": "🩹",
     "question_text": "If you bump into someone by accident, you should say... 🩹", "question_type": "social_situation",
     "options": ["Sorry", "Go away", "Hello", "Nothing"], "correct_answer": "Sorry",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "social_easy_007", "topic": "Social Recognition", "difficulty": 1, "emoji": "🤲",
     "question_text": "When you want to ask for something nicely, you use the word... 🤲", "question_type": "social_situation",
     "options": ["Please", "Now", "Give me", "Thanks"], "correct_answer": "Please",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "social_easy_008", "topic": "Social Recognition", "difficulty": 1, "emoji": "😮",
     "question_text": "Which face shows someone is surprised? 😮", "question_type": "facial_expression_identification",
     "options": ["Eyes wide, mouth open 😮", "Eyes closed, sleeping 😴", "Frowning face 😢", "Smiling face 😊"], "correct_answer": "Eyes wide, mouth open 😮",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "social_easy_009", "topic": "Social Recognition", "difficulty": 1, "emoji": "👋",
     "question_text": "When it is time to leave, you say... 👋", "question_type": "social_situation",
     "options": ["Hello", "Goodbye", "Please", "Welcome"], "correct_answer": "Goodbye",
     "sensory_load": "low", "estimated_time": 10},

    {"question_id": "social_easy_010", "topic": "Social Recognition", "difficulty": 1, "emoji": "👂",
     "question_text": "If a friend is talking to you, what is the best thing to do? 👂", "question_type": "social_situation",
     "options": ["Listen to them", "Walk away", "Start singing", "Cover your ears"], "correct_answer": "Listen to them",
     "sensory_load": "low", "estimated_time": 10},

    # SOCIAL RECOGNITION — Medium (10)
    {"question_id": "social_medium_001", "topic": "Social Recognition", "difficulty": 2, "emoji": "😮",
     "question_text": "Someone's eyes are wide and their mouth is open. How do they feel? 😮", "question_type": "emotion_recognition",
     "options": ["Surprised", "Angry", "Sleepy", "Bored"], "correct_answer": "Surprised",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "social_medium_002", "topic": "Social Recognition", "difficulty": 2, "emoji": "🤗",
     "question_text": "Your friend falls down on the playground. What should you do? 🤗", "question_type": "social_situation",
     "options": ["Help them up", "Walk away", "Laugh", "Ignore them"], "correct_answer": "Help them up",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "social_medium_003", "topic": "Social Recognition", "difficulty": 2, "emoji": "🙋",
     "question_text": "In class, when you want to speak, what should you do? 🙋", "question_type": "social_situation",
     "options": ["Raise your hand", "Shout out loud", "Stand on the chair", "Whisper to your neighbor"], "correct_answer": "Raise your hand",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "social_medium_004", "topic": "Social Recognition", "difficulty": 2, "emoji": "👩‍🏫",
     "question_text": "If your teacher is explaining a lesson, you should... 👩‍🏫", "question_type": "social_situation",
     "options": ["Listen and look at the teacher", "Draw on the desk", "Talk to your friend", "Look out the window"], "correct_answer": "Listen and look at the teacher",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "social_medium_005", "topic": "Social Recognition", "difficulty": 2, "emoji": "🧸",
     "question_text": "If you want to play with a toy that someone else has, you should... 🧸", "question_type": "social_situation",
     "options": ["Ask if you can take turns", "Grab it from them", "Scream loudly", "Throw another toy at them"], "correct_answer": "Ask if you can take turns",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "social_medium_006", "topic": "Social Recognition", "difficulty": 2, "emoji": "😢",
     "question_text": "If you see a classmate sitting alone and crying, they might feel... 😢", "question_type": "emotion_recognition",
     "options": ["Sad", "Happy", "Excited", "Angry"], "correct_answer": "Sad",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "social_medium_007", "topic": "Social Recognition", "difficulty": 2, "emoji": "🎁",
     "question_text": "Your mom gives you a present. How do you feel? 🎁", "question_type": "emotion_recognition",
     "options": ["Sad", "Scared", "Happy", "Angry"], "correct_answer": "Happy",
     "sensory_load": "medium", "estimated_time": 12},

    {"question_id": "social_medium_008", "topic": "Social Recognition", "difficulty": 2, "emoji": "🍪",
     "question_text": "A friend smiles and shares their cookies with you. This is... 🍪", "question_type": "social_situation",
     "options": ["Kind", "Mean", "Scary", "Bad"], "correct_answer": "Kind",
     "sensory_load": "medium", "estimated_time": 12},

    {"question_id": "social_medium_009", "topic": "Social Recognition", "difficulty": 2, "emoji": "🚪",
     "question_text": "What should you do before entering someone's room if the door is closed? 🚪", "question_type": "social_situation",
     "options": ["Knock on the door", "Open it quickly", "Run away", "Scream hello"], "correct_answer": "Knock on the door",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "social_medium_010", "topic": "Social Recognition", "difficulty": 2, "emoji": "🎲",
     "question_text": "When we play a game, it is important to... 🎲", "question_type": "social_situation",
     "options": ["Follow the rules and take turns", "Always win", "Cheat to win", "Throw the board if we lose"], "correct_answer": "Follow the rules and take turns",
     "sensory_load": "medium", "estimated_time": 15},

    # SOCIAL RECOGNITION — Hard (10)
    {"question_id": "social_hard_001", "topic": "Social Recognition", "difficulty": 3, "emoji": "😤",
     "question_text": "Your friend took your toy without asking. What is the BEST thing to do? 😤", "question_type": "social_situation",
     "options": ["Ask for it back nicely", "Grab it back and hit them", "Cry and scream", "Hide their shoes"], "correct_answer": "Ask for it back nicely",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "social_hard_002", "topic": "Social Recognition", "difficulty": 3, "emoji": "😟",
     "question_text": "Someone looks worried with their eyebrows furrowed and mouth tense. They feel... 😟", "question_type": "emotion_recognition",
     "options": ["Anxious or Worried", "Happy and Excited", "Bored and Tired", "Angry and Loud"], "correct_answer": "Anxious or Worried",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "social_hard_003", "topic": "Social Recognition", "difficulty": 3, "emoji": "🤔",
     "question_text": "Your friend is sitting alone and looks sad. What is a helpful thing to say? 🤔", "question_type": "social_situation",
     "options": ["Are you okay? Do you want to play?", "Why are you crying? Go away.", "Look at me!", "Nothing"], "correct_answer": "Are you okay? Do you want to play?",
     "sensory_load": "medium", "estimated_time": 20},

    {"question_id": "social_hard_004", "topic": "Social Recognition", "difficulty": 3, "emoji": "⌚",
     "question_text": "If someone is talking to you but looking away and checking their watch, they might be... ⌚", "question_type": "emotion_recognition",
     "options": ["Interested", "Bored or in a hurry", "Very happy", "Angry at you"], "correct_answer": "Bored or in a hurry",
     "sensory_load": "high", "estimated_time": 20},

    {"question_id": "social_hard_005", "topic": "Social Recognition", "difficulty": 3, "emoji": "🎧",
     "question_text": "If you feel overwhelmed by a loud noise, a good thing to do is... 🎧", "question_type": "social_situation",
     "options": ["Ask to go to a quiet place or cover ears", "Scream as loud as you can", "Hit the source of the noise", "Run into the street"], "correct_answer": "Ask to go to a quiet place or cover ears",
     "sensory_load": "high", "estimated_time": 20},

    {"question_id": "social_hard_006", "topic": "Social Recognition", "difficulty": 3, "emoji": "🏆",
     "question_text": "If you win a game, what is the best way to show good sportsmanship? 🏆", "question_type": "social_situation",
     "options": ["Say 'Good game' to the other players", "Brag about how great you are", "Make fun of the losers", "Dance and shout 'You lost'"], "correct_answer": "Say 'Good game' to the other players",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "social_hard_007", "topic": "Social Recognition", "difficulty": 3, "emoji": "🗣️",
     "question_text": "If a friend is talking, how do we show we are listening? 🗣️", "question_type": "social_situation",
     "options": ["Look towards them and keep quiet", "Look at the floor and hum", "Talk over them", "Play with a tablet"], "correct_answer": "Look towards them and keep quiet",
     "sensory_load": "medium", "estimated_time": 18},

    {"question_id": "social_hard_008", "topic": "Social Recognition", "difficulty": 3, "emoji": "✋",
     "question_text": "If someone says 'No, please stop,' what is the correct action? ✋", "question_type": "social_situation",
     "options": ["Stop what you are doing immediately", "Keep doing it as a joke", "Get angry at them", "Run away"], "correct_answer": "Stop what you are doing immediately",
     "sensory_load": "medium", "estimated_time": 15},

    {"question_id": "social_hard_009", "topic": "Social Recognition", "difficulty": 3, "emoji": "😠",
     "question_text": "If a classmate is angry with you, the best way to resolve it is to... 😠", "question_type": "social_situation",
     "options": ["Talk calmly and listen to why they are angry", "Scream back at them", "Ignore them forever", "Tell everyone they are mean"], "correct_answer": "Talk calmly and listen to why they are angry",
     "sensory_load": "high", "estimated_time": 20},

    {"question_id": "social_hard_010", "topic": "Social Recognition", "difficulty": 3, "emoji": "👥",
     "question_text": "When you are working in a group, what should you do? 👥", "question_type": "social_situation",
     "options": ["Share ideas and work together", "Do all the work yourself", "Let others do everything", "Make your own separate team"], "correct_answer": "Share ideas and work together",
     "sensory_load": "high", "estimated_time": 20},
]


def seed_questions(_db):
    """Insert question bank into the database if the table is empty."""
    count = Question.query.count()
    if count > 0:
        print(f"[INFO] Questions table already has {count} rows. Skipping seed.")
        return

    for q_data in QUESTION_BANK:
        q = Question(
            question_id=q_data["question_id"],
            topic=q_data["topic"],
            difficulty=q_data["difficulty"],
            question_type=q_data["question_type"],
            question_text=q_data["question_text"],
            options=json.dumps(q_data["options"]),
            correct_answer=q_data["correct_answer"],
            sensory_load=q_data["sensory_load"],
            estimated_time=q_data["estimated_time"],
            emoji=q_data.get("emoji", "❓"),
        )
        _db.session.add(q)

    _db.session.commit()
    print(f"[INFO] Seeded {len(QUESTION_BANK)} questions into the database.")
