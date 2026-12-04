"""
ASD Adaptive Learning System — Flask Application
==================================================
Lean entry point: defines routes and starts the server.
All ML logic lives in emotion_engine.py.
All camera/pipeline logic lives in camera.py.
"""

from flask import Flask, render_template, jsonify, session, redirect, url_for, request
import threading
import os
import time
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt

# Import emotion and content mappings for full state reset
from config import EMOTION_EMOJI, CONTENT_MAP, ENGAGEMENT_EMA_ALPHA, get_active_production_config
from multimodal import (
    EngagementTemporalSmoother,
    canonical_unavailable,
    engagement_score,
    estimate_engagement_canonical,
    fuse_canonical_emotions,
    fuse_emotion,
    response_time_score,
)

# ── Config — single source of truth for all constants ─────────────────────────
from config import SECRET_KEY

# ── Question Engine ───────────────────────────────────────────────────────────
from question_engine import (
    init_question_engine, seed_questions,
    select_next_question, select_next_question_experimental,
    update_bkt, calculate_reward, calculate_experimental_reward,
)

_engagement_smoother = EngagementTemporalSmoother(method="ema", alpha=ENGAGEMENT_EMA_ALPHA, window_size=5)

# ── Camera / ML pipeline (imported from new modules) ─────────────────────────
from camera import (
    get_lock, get_state,
    start_camera_pipeline, session_timer,
)

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="../templates", static_folder="../static")

# ── Auth / DB config ──────────────────────────────────────────────────────────
app.config["SECRET_KEY"]                  = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"]          = 16 * 1024 * 1024
app.config["SQLALCHEMY_DATABASE_URI"]     = "sqlite:///" + os.path.join(
    os.path.abspath(os.path.dirname(__file__)), "..", "users.db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
print("[INFO] Active Production Config:", get_active_production_config())

db     = SQLAlchemy(app)
bcrypt = Bcrypt(app)

from auth import init_auth, login_required
User = init_auth(app, db, bcrypt)

# Initialize question engine models at module level (safe: only builds SQLAlchemy
# model classes, does NOT create tables or seed data).
# This ensures QuestionAttempt/ChildMastery are never None when routes run,
# regardless of whether the app was started via __main__ or imported by tests.
init_question_engine(db)

# Grab references to shared lock and state from camera module
_lock = get_lock()
state = get_state()


# ── Flask routes ───────────────────────────────────────────────────────────────

@app.route("/")
@app.route("/dashboard")
@login_required
def index():
    from auth import User
    user = db.session.get(User, session.get("user_id"))
    if not user:
        return redirect(url_for("auth.logout"))

    if user.role == "parent":
        return redirect(url_for("parent_dashboard"))
    elif user.role == "teacher":
        return redirect(url_for("teacher_dashboard"))

    username = session.get("username", "User")
    return render_template("index.html", username=username)


@app.route("/start_camera")
@login_required
def start_camera():
    from datetime import datetime
    session["served_question_ids"] = []
    session.modified = True
    with _lock:
        if state["camera_running"]:
            return jsonify({"status": "already running"})
        state.update({
            "camera_running": True,
            "session_seconds": 0,
            "engaged_frames": 0,
            "total_frames": 0,
            "alerts": 0,
            "history": [],
            "fps": 0.0,
            "session_start_time": datetime.utcnow(),
            "attention_scores": [],
            "emotion_counts": {"Happy": 0, "Neutral": 0, "Sad": 0, "Angry": 0},
            # Reset dynamic metrics
            "face_detected": False,
            "emotion": "Neutral",
            "emoji": EMOTION_EMOJI.get("Neutral", "😐"),
            "confidence": 0.0,
            "voice_emotion": "Neutral",
            "voice_confidence": 0.0,
            "fused_emotion": "Neutral",
            "fused_emoji": "😐",
            "gaze_score": None,
            "gaze_confidence": 0.0,
            "engagement_features": [],
            "task_accuracy": None,
            "response_time_score": None,
            "interaction_score": None,
            "voice_observed_at": None,
            "interaction_observed_at": None,
            "attention": 0,
            "engagement": "disengaged",
            "content": CONTENT_MAP["Neutral"],
            "frame_b64": None,
            "points": 0,
            "streak": 0,
            "mastery": 0,
            "difficulty": "Easy",
        })
    if not app.config.get("TESTING"):
        threading.Thread(target=start_camera_pipeline, daemon=True).start()
        threading.Thread(target=session_timer, daemon=True).start()
    return jsonify({"status": "camera started"})


@app.route("/stop_camera")
@login_required
def stop_camera():
    from datetime import datetime
    from auth import LearningSession
    from question_engine import QuestionAttempt, ChildMastery

    with _lock:
        if not state["camera_running"]:
            return jsonify({"status": "camera stopped"})
        
        state["camera_running"] = False
        duration = state.get("session_seconds", 0)
        start_time = state.get("session_start_time", datetime.utcnow())
        
        # Calculate dominant emotion
        emotion_counts = state.get("emotion_counts", {"Happy": 0, "Neutral": 0, "Sad": 0, "Angry": 0})
        dominant_emotion = max(emotion_counts, key=emotion_counts.get) if any(emotion_counts.values()) else "Neutral"
        
        # Calculate average attention
        attn_list = state.get("attention_scores", [])
        avg_attention = round(sum(attn_list) / len(attn_list)) if attn_list else 0

    child_id = session.get("child_id")
    if child_id:
        # Query question attempts made since session start
        attempts = QuestionAttempt.query.filter(
            QuestionAttempt.child_id == child_id,
            QuestionAttempt.timestamp >= start_time
        ).all()
        
        questions_answered = len(attempts)
        correct_answers = sum(1 for a in attempts if a.is_correct)
        accuracy = round((correct_answers / questions_answered) * 100, 1) if questions_answered > 0 else 0.0
        
        # Query overall mastery
        all_mastery = ChildMastery.query.filter_by(child_id=child_id).all()
        if all_mastery:
            avg_mastery = sum(m.p_know for m in all_mastery) / len(all_mastery)
            overall_mastery = round(avg_mastery * 100)
        else:
            overall_mastery = 0
            
        # Create session record
        ls = LearningSession(
            child_id=child_id,
            session_date=start_time,
            duration=duration,
            questions_answered=questions_answered,
            correct_answers=correct_answers,
            accuracy=accuracy,
            dominant_emotion=dominant_emotion,
            average_attention=avg_attention,
            overall_mastery=overall_mastery
        )
        db.session.add(ls)
        db.session.commit()
        print(f"[INFO] Saved LearningSession: child_id={child_id}, duration={duration}s, questions={questions_answered}, accuracy={accuracy}%, dominant_emotion={dominant_emotion}")

    return jsonify({"status": "camera stopped"})


@app.route("/get_state")
@login_required
def get_state_route():
    with _lock:
        total   = state["total_frames"]
        engaged = state["engaged_frames"]
        eng_pct = round(engaged / total * 100) if total > 0 else 0
        secs    = state["session_seconds"]
        return jsonify({
            "camera_running":  state["camera_running"],
            "face_detected":   state["face_detected"],
            "emotion":         state["emotion"],
            "emoji":           state["emoji"],
            "confidence":      round(state["confidence"]),
            "voice_emotion":   state["voice_emotion"],
            "voice_confidence": round(state["voice_confidence"]),
            "fused_emotion":   state["fused_emotion"],
            "fused_emoji":     state["fused_emoji"],
            "gaze_score":      state.get("gaze_score"),
            "gaze_confidence": round(state.get("gaze_confidence", 0.0), 3),
            "engagement_features": state.get("engagement_features", []),
            "task_accuracy": state.get("task_accuracy"),
            "response_time_score": state.get("response_time_score"),
            "interaction_score": state.get("interaction_score"),
            "attention":       state["attention"],
            "engagement":      state["engagement"],
            "content":         state["content"],
            "session_time":    f"{secs//60:02d}:{secs%60:02d}",
            "session_seconds": secs,
            "engaged_pct":     eng_pct,
            "total_frames":    total,
            "alerts":          state["alerts"],
            "fps":             state["fps"],
            "history":         state["history"][-20:],
            "frame_b64":       state["frame_b64"],
            "points":          state["points"],
            "streak":          state["streak"],
            "mastery":         state["mastery"],
            "difficulty":      state["difficulty"],
        })


@app.route("/api/voice-emotion", methods=["POST"])
@login_required
def handle_voice_emotion():
    import tempfile
    from voice_engine import predict_voice_emotion, predict_voice_emotion_canonical
    from auth import EmotionLog
    from config import (
        EMOTION_EMOJI, ENABLE_EXPERIMENTAL_FUSION, FUSION_MODE,
    )
    from multimodal import canonical_unavailable, fuse_canonical_emotions

    if "audio" not in request.files:
        return jsonify({"success": False, "error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    if audio_file.filename == "":
        return jsonify({"success": False, "error": "No selected file"}), 400

    # Defensive check: verify uploaded audio is not empty (< 44 bytes minimum for WAV header)
    audio_file.seek(0, os.SEEK_END)
    file_size = audio_file.tell()
    audio_file.seek(0)
    if file_size < 44:
        return jsonify({"success": False, "error": "Empty or corrupted audio file provided"}), 400

    import uuid
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, f"voice_{uuid.uuid4().hex}.wav")
    try:
        audio_file.save(temp_path)
        
        with _lock:
            face_emo = state.get("emotion", "Neutral")
            face_conf = state.get("confidence", 0.0) / 100.0
            face_detected = bool(state.get("face_detected", False))

        if ENABLE_EXPERIMENTAL_FUSION:
            v_canon = predict_voice_emotion_canonical(temp_path)
            is_fallback = bool(v_canon.get("is_fallback", False))
            voice_emo = (v_canon.get("predicted_emotion") or "Unavailable").lower()
            voice_conf = float(v_canon.get("confidence", 0.0)) if v_canon.get("available") else 0.0
            if face_detected and face_emo in ("Angry", "Happy", "Neutral", "Sad") and face_conf > 0:
                f_canon = {
                    "probabilities": {
                        e: (face_conf if e == face_emo else (1.0 - face_conf) / 3.0)
                        for e in ("Angry", "Happy", "Neutral", "Sad")
                    },
                    "predicted_emotion": face_emo,
                    "confidence": face_conf,
                    "available": True,
                    "signal_quality": 0.85,
                    "timestamp": time.time(),
                    "model_id": "facial_state",
                    "is_fallback": False,
                }
            else:
                f_canon = canonical_unavailable("facial_state", "no_face_detected")
            fused_canon = fuse_canonical_emotions(f_canon, v_canon, strategy=FUSION_MODE)
            f_emo = face_emo.capitalize() if face_detected and face_emo else "Unavailable"
            v_emo = v_canon["predicted_emotion"] if v_canon.get("available") else "Unavailable"
            fused_emo = fused_canon["predicted_emotion"] if fused_canon.get("available") else "Unavailable"
            fused_emoji = EMOTION_EMOJI.get(fused_emo, "❓") if fused_emo != "Unavailable" else "❓"
            sess_key = str(session.get("child_id") or session.get("user_id") or "default")
            with _lock:
                sess_map = state.setdefault("_session_states", {})
                sess_map[sess_key] = {
                    "voice_canonical": v_canon,
                    "fused_canonical": fused_canon,
                    "updated_at": time.time(),
                }
        else:
            pred = predict_voice_emotion(temp_path, face_emotion=face_emo)
            voice_emo = pred["emotion"]
            voice_conf = pred["confidence"]
            is_fallback = pred.get("fallback", False)

            f_emo = face_emo.capitalize() if face_emo else "Neutral"
            v_emo = voice_emo.capitalize() if voice_emo else "Neutral"

            fused_emo = fuse_emotion(
                f_emo, face_conf, v_emo, 0.0 if is_fallback else voice_conf
            )
            fused_emoji = EMOTION_EMOJI.get(fused_emo, "😐")
        
        with _lock:
            state["voice_emotion"] = v_emo
            state["voice_confidence"] = 0.0 if is_fallback else voice_conf * 100.0
            state["voice_observed_at"] = time.time()
            state["fused_emotion"] = fused_emo
            state["fused_emoji"] = fused_emoji
            score, features = engagement_score(
                face_emotion=f_emo, face_confidence=face_conf,
                voice_emotion=v_emo,
                voice_confidence=0.0 if is_fallback else voice_conf,
                gaze_score=state.get("gaze_score"),
                gaze_confidence=state.get("gaze_confidence", 0.0),
                task_accuracy=state.get("task_accuracy"),
                response_time_score=state.get("response_time_score"),
                interaction_score=state.get("interaction_score"),
            )
            if score is not None:
                state["attention"] = score
                state["engagement"] = "engaged" if score >= 50 else "disengaged"
                state["engagement_features"] = features
            
        child_id = session.get("child_id")
        if child_id:
            try:
                log = EmotionLog(
                    child_id=child_id,
                    face_emotion=f_emo,
                    face_confidence=round(face_conf * 100, 1),
                    voice_emotion=v_emo,
                    voice_confidence=round(voice_conf * 100, 1),
                    fused_emotion=fused_emo
                )
                db.session.add(log)
                db.session.commit()
            except Exception as e:
                print(f"[WARNING] Failed to save EmotionLog to DB: {e}")
                db.session.rollback()
                
        return jsonify({
            "success": True,
            "voice_emotion": v_emo,
            "voice_confidence": round(voice_conf * 100, 1),
            "face_emotion": f_emo,
            "face_confidence": round(face_conf * 100, 1),
            "fused_emotion": fused_emo,
            "fused_emoji": fused_emoji,
            "engagement_features": state.get("engagement_features", []),
            "attention": state.get("attention", 0),
            "engagement": state.get("engagement", "disengaged"),
            "fallback": is_fallback
        })
    except Exception as e:
        print(f"[ERROR] In /api/voice-emotion endpoint: {e}")
        return jsonify({"success": False, "error": str(e)}), 500
    finally:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            pass


@app.route("/add_points", methods=["POST"])
@login_required
def add_points():
    with _lock:
        state["points"] += 10
        state["streak"] += 1
        state["mastery"] = min(100, state["mastery"] + 5)
        points = state["points"]
        streak = state["streak"]
        mastery = state["mastery"]
    return jsonify({
        "status": "success",
        "points": points,
        "streak": streak,
        "mastery": mastery
    })


@app.route("/reset_streak", methods=["POST"])
@login_required
def reset_streak_route():
    with _lock:
        state["streak"] = 0
    return jsonify({"status": "success"})


@app.route("/get_frame")
@login_required
def get_frame():
    with _lock:
        return jsonify({"frame": state["frame_b64"]})


# ── Page Routes for Dashboards ──────────────────────────────────────────────────

@app.route("/parent/dashboard")
@login_required
def parent_dashboard():
    from auth import User
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "parent":
        return redirect("/")
    return render_template("parent_dashboard.html", username=user.username)


@app.route("/teacher/dashboard")
@login_required
def teacher_dashboard():
    from auth import User
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return redirect("/")
    return render_template("teacher_dashboard.html", username=user.username)


# ── Relationship APIs ──────────────────────────────────────────────────────────

@app.route("/api/parent/link-child", methods=["POST"])
@login_required
def parent_link_child():
    from auth import User, ChildProfile, ParentChildMap
    
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "parent":
        return jsonify({"error": "Unauthorized. Only parents can link children."}), 403

    data = request.get_json(silent=True)
    if not data or "child_id" not in data:
        return jsonify({"error": "Child ID is required."}), 400

    child_id = data["child_id"].strip().upper()

    child = ChildProfile.query.filter_by(child_id=child_id).first()
    if not child:
        return jsonify({"error": f"Child with ID {child_id} does not exist."}), 404

    existing = ParentChildMap.query.filter_by(parent_user_id=user.id, child_id=child_id).first()
    if existing:
        return jsonify({"message": "Child already linked to this parent."}), 200

    link = ParentChildMap(parent_user_id=user.id, child_id=child_id)
    db.session.add(link)
    db.session.commit()

    return jsonify({"message": "Child linked successfully", "child_name": child.child_name}), 200


@app.route("/api/teacher/assign-child", methods=["POST"])
@login_required
def teacher_assign_child():
    from auth import User, ChildProfile, TeacherChildMap

    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return jsonify({"error": "Unauthorized. Only teachers can assign children."}), 403

    data = request.get_json(silent=True)
    if not data or "child_id" not in data:
        return jsonify({"error": "Child ID is required."}), 400

    child_id = data["child_id"].strip().upper()

    child = ChildProfile.query.filter_by(child_id=child_id).first()
    if not child:
        return jsonify({"error": f"Child with ID {child_id} does not exist."}), 404

    existing = TeacherChildMap.query.filter_by(teacher_user_id=user.id, child_id=child_id).first()
    if existing:
        return jsonify({"message": "Child already assigned to this teacher."}), 200

    assignment = TeacherChildMap(teacher_user_id=user.id, child_id=child_id)
    db.session.add(assignment)
    db.session.commit()

    return jsonify({"message": "Child assigned successfully", "child_name": child.child_name}), 200


@app.route("/api/child/profile/<child_id>", methods=["GET"])
@login_required
def get_child_profile(child_id):
    from auth import ChildProfile
    
    child_id = child_id.strip().upper()
    child = ChildProfile.query.filter_by(child_id=child_id).first()
    if not child:
        return jsonify({"error": f"Child with ID {child_id} not found."}), 404
        
    return jsonify(child.to_dict()), 200


@app.route("/api/parent/children", methods=["GET"])
@login_required
def get_parent_children():
    from auth import User, ChildProfile, ParentChildMap

    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "parent":
        return jsonify({"error": "Unauthorized. Only parents can view linked children."}), 403

    linked_children = db.session.query(ChildProfile, ParentChildMap.linked_at).\
        join(ParentChildMap, ChildProfile.child_id == ParentChildMap.child_id).\
        filter(ParentChildMap.parent_user_id == user.id).all()

    result = []
    for child, linked_at in linked_children:
        child_dict = child.to_dict()
        child_dict["linked_at"] = linked_at.isoformat() if linked_at else None
        result.append(child_dict)

    return jsonify(result), 200


@app.route("/api/teacher/children", methods=["GET"])
@login_required
def get_teacher_children():
    from auth import User, ChildProfile, TeacherChildMap, LearningSession
    from question_engine import QuestionAttempt, ChildMastery
    
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return jsonify({"error": "Unauthorized. Only teachers can view assigned children."}), 403

    assigned_children = db.session.query(ChildProfile, TeacherChildMap.assigned_at).\
        join(TeacherChildMap, ChildProfile.child_id == TeacherChildMap.child_id).\
        filter(TeacherChildMap.teacher_user_id == user.id).all()

    result = []
    for child, assigned_at in assigned_children:
        child_id = child.child_id
        
        # Calculate Mastery: average of ChildMastery.p_know
        mastery_records = ChildMastery.query.filter_by(child_id=child_id).all()
        if mastery_records:
            avg_mastery = sum(m.p_know for m in mastery_records) / len(mastery_records)
            current_mastery = round(avg_mastery * 100)
        else:
            current_mastery = 0
            
        # Calculate Accuracy and Questions Completed
        total_attempts = QuestionAttempt.query.filter_by(child_id=child_id).count()
        correct_attempts = QuestionAttempt.query.filter_by(child_id=child_id, is_correct=True).count()
        accuracy = round((correct_attempts / total_attempts) * 100, 1) if total_attempts > 0 else 0
        
        # Get Last Session Date
        last_session = LearningSession.query.filter_by(child_id=child_id).\
            order_by(LearningSession.session_date.desc()).first()
        last_session_date = last_session.session_date.isoformat() if last_session else None
        
        child_dict = {
            "child_id": child.child_id,
            "child_name": child.child_name,
            "age": child.age,
            "sensory_sensitivity": child.sensory_sensitivity,
            "preferred_modality": child.preferred_modality,
            "assigned_at": assigned_at.isoformat() if assigned_at else None,
            "current_mastery": current_mastery,
            "accuracy": accuracy,
            "last_session_date": last_session_date,
            "total_questions_answered": total_attempts
        }
        result.append(child_dict)

    return jsonify(result), 200


@app.route("/api/teacher/child/<child_id>", methods=["GET"])
@login_required
def get_teacher_child_detail(child_id):
    from auth import User, ChildProfile, TeacherChildMap, LearningSession
    from question_engine import QuestionAttempt, ChildMastery
    
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return jsonify({"error": "Unauthorized"}), 403

    child_id = child_id.strip().upper()
    
    # Verify child is assigned to this teacher
    assignment = TeacherChildMap.query.filter_by(teacher_user_id=user.id, child_id=child_id).first()
    if not assignment:
        return jsonify({"error": "Unauthorized or child not assigned to you."}), 403

    child = ChildProfile.query.filter_by(child_id=child_id).first()
    if not child:
        return jsonify({"error": "Child profile not found."}), 404

    # Calculate metrics
    mastery_records = ChildMastery.query.filter_by(child_id=child_id).all()
    if mastery_records:
        avg_mastery = sum(m.p_know for m in mastery_records) / len(mastery_records)
        overall_mastery = round(avg_mastery * 100)
    else:
        overall_mastery = 0

    total_attempts = QuestionAttempt.query.filter_by(child_id=child_id).count()
    correct_attempts = QuestionAttempt.query.filter_by(child_id=child_id, is_correct=True).count()
    accuracy = round((correct_attempts / total_attempts) * 100, 1) if total_attempts > 0 else 0

    session_count = LearningSession.query.filter_by(child_id=child_id).count()
    
    # Current streak
    attempts_sorted = QuestionAttempt.query.filter_by(child_id=child_id).order_by(QuestionAttempt.timestamp.desc()).all()
    streak = 0
    for a in attempts_sorted:
        if a.is_correct:
            streak += 1
        else:
            break

    # Topic Mastery progress bars
    topic_mastery = {
        "Colours": 0,
        "Shapes": 0,
        "Social Recognition": 0
    }
    for m in mastery_records:
        if m.topic in topic_mastery:
            topic_mastery[m.topic] = round(m.p_know * 100)

    # Badges
    correct_count = QuestionAttempt.query.filter_by(child_id=child_id, is_correct=True).count()
    points = correct_count * 10
    
    # Max streak for badges
    max_streak = 0
    curr_streak = 0
    for a in reversed(attempts_sorted): # reverse so it's chronologically ascending
        if a.is_correct:
            curr_streak += 1
            if curr_streak > max_streak:
                max_streak = curr_streak
        else:
            curr_streak = 0
            
    badges = []
    if points >= 50:
        badges.append({"name": "Bronze Focus", "desc": "Reached 50 XP!", "icon": "🥉", "class": "bronze"})
    if points >= 100:
        badges.append({"name": "Silver Focus", "desc": "Reached 100 XP!", "icon": "🥈", "class": "silver"})
    if points >= 200:
        badges.append({"name": "Gold Focus", "desc": "Reached 200 XP!", "icon": "🥇", "class": "gold"})
    if max_streak >= 5:
        badges.append({"name": "Streak Master", "desc": "5 correct answers in a row!", "icon": "🔥", "class": "streak-master"})
        
    has_high_attention_session = LearningSession.query.filter(
        LearningSession.child_id == child_id,
        LearningSession.average_attention >= 80
    ).first()
    if has_high_attention_session:
        badges.append({"name": "Attention Guru", "desc": "Maintained attention above 80%!", "icon": "👑", "class": "attention-guru"})

    return jsonify({
        "child_id": child.child_id,
        "child_name": child.child_name,
        "age": child.age,
        "sensory_sensitivity": child.sensory_sensitivity,
        "preferred_modality": child.preferred_modality,
        "overall_mastery": overall_mastery,
        "accuracy": accuracy,
        "session_count": session_count,
        "questions_completed": total_attempts,
        "current_streak": streak,
        "topic_mastery": topic_mastery,
        "badges": badges
    }), 200


@app.route("/api/teacher/analytics", methods=["GET"])
@login_required
def get_teacher_analytics():
    from auth import User, TeacherChildMap, LearningSession
    from question_engine import QuestionAttempt, ChildMastery
    
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return jsonify({"error": "Unauthorized"}), 403
        
    # Get assigned children IDs
    assigned_mappings = TeacherChildMap.query.filter_by(teacher_user_id=user.id).all()
    child_ids = [m.child_id for m in assigned_mappings]
    
    if not child_ids:
        return jsonify({
            "total_assigned_children": 0,
            "total_sessions": 0,
            "average_mastery": 0,
            "average_accuracy": 0,
            "total_questions_answered": 0
        }), 200
        
    total_assigned_children = len(child_ids)
    
    # Total sessions
    total_sessions = LearningSession.query.filter(LearningSession.child_id.in_(child_ids)).count()
    
    # Total questions answered (attempts)
    total_questions_answered = QuestionAttempt.query.filter(QuestionAttempt.child_id.in_(child_ids)).count()
    
    # Average accuracy
    correct_questions = QuestionAttempt.query.filter(
        QuestionAttempt.child_id.in_(child_ids),
        QuestionAttempt.is_correct == True
    ).count()
    
    average_accuracy = round((correct_questions / total_questions_answered) * 100, 1) if total_questions_answered > 0 else 0
    
    # Average mastery (average of all p_know records for these children)
    mastery_records = ChildMastery.query.filter(ChildMastery.child_id.in_(child_ids)).all()
    if mastery_records:
        average_mastery = round((sum(r.p_know for r in mastery_records) / len(mastery_records)) * 100, 1)
    else:
        average_mastery = 0.0
        
    return jsonify({
        "total_assigned_children": total_assigned_children,
        "total_sessions": total_sessions,
        "average_mastery": average_mastery,
        "average_accuracy": average_accuracy,
        "total_questions_answered": total_questions_answered
    }), 200


@app.route("/api/teacher/sessions/<child_id>", methods=["GET"])
@login_required
def get_teacher_child_sessions(child_id):
    from auth import User, TeacherChildMap, LearningSession
    
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return jsonify({"error": "Unauthorized"}), 403

    child_id = child_id.strip().upper()
    
    # Verify child is assigned to this teacher
    assignment = TeacherChildMap.query.filter_by(teacher_user_id=user.id, child_id=child_id).first()
    if not assignment:
        return jsonify({"error": "Unauthorized or child not assigned to you."}), 403

    sessions = LearningSession.query.filter_by(child_id=child_id).order_by(LearningSession.session_date.desc()).all()
    
    return jsonify([s.to_dict() for s in sessions]), 200


# ── Parent Dashboard APIs ───────────────────────────────────────────────────

@app.route("/api/parent/child/<child_id>", methods=["GET"])
@login_required
def get_parent_child_detail(child_id):
    from auth import User, ChildProfile, ParentChildMap
    
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "parent":
        return jsonify({"error": "Unauthorized. Only parents can access child details."}), 403

    child_id = child_id.strip().upper()
    
    # Verify child is linked to this parent
    link = ParentChildMap.query.filter_by(parent_user_id=user.id, child_id=child_id).first()
    if not link:
        return jsonify({"error": "Unauthorized or child not linked to you."}), 403

    child = ChildProfile.query.filter_by(child_id=child_id).first()
    if not child:
        return jsonify({"error": "Child profile not found."}), 404

    return jsonify(child.to_dict()), 200


@app.route("/api/parent/progress/<child_id>", methods=["GET"])
@login_required
def get_parent_child_progress(child_id):
    from auth import User, ParentChildMap, LearningSession
    from question_engine import QuestionAttempt, ChildMastery
    
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "parent":
        return jsonify({"error": "Unauthorized"}), 403

    child_id = child_id.strip().upper()
    
    # Verify child is linked to this parent
    link = ParentChildMap.query.filter_by(parent_user_id=user.id, child_id=child_id).first()
    if not link:
        return jsonify({"error": "Unauthorized or child not linked to you."}), 403

    # Calculate metrics
    mastery_records = ChildMastery.query.filter_by(child_id=child_id).all()
    
    colours_mastery = 0
    shapes_mastery = 0
    social_mastery = 0
    
    for m in mastery_records:
        if m.topic == "Colours":
            colours_mastery = round(m.p_know * 100)
        elif m.topic == "Shapes":
            shapes_mastery = round(m.p_know * 100)
        elif m.topic == "Social Recognition":
            social_mastery = round(m.p_know * 100)
            
    if mastery_records:
        avg_mastery = sum(m.p_know for m in mastery_records) / len(mastery_records)
        overall_mastery = round(avg_mastery * 100)
    else:
        overall_mastery = 0

    total_attempts = QuestionAttempt.query.filter_by(child_id=child_id).count()
    correct_attempts = QuestionAttempt.query.filter_by(child_id=child_id, is_correct=True).count()
    accuracy = round((correct_attempts / total_attempts) * 100, 1) if total_attempts > 0 else 0

    session_count = LearningSession.query.filter_by(child_id=child_id).count()
    
    # Current streak
    attempts_sorted = QuestionAttempt.query.filter_by(child_id=child_id).order_by(QuestionAttempt.timestamp.desc()).all()
    streak = 0
    for a in attempts_sorted:
        if a.is_correct:
            streak += 1
        else:
            break

    # Generate Learning Insights
    insights = []
    strongest_topic = None
    strongest_val = -1
    weakest_topic = None
    weakest_val = 200
    
    topic_vals = [("Colours", colours_mastery), ("Shapes", shapes_mastery), ("Social Recognition", social_mastery)]
    for topic, val in topic_vals:
        if val > strongest_val:
            strongest_val = val
            strongest_topic = topic
        if val < weakest_val:
            weakest_val = val
            weakest_topic = topic
            
    if strongest_topic and strongest_val >= 70:
        insights.append(f"Your child is performing strongly in {strongest_topic}. 🌟")
    else:
        insights.append("Your child is making steady progress across all learning areas. 📈")
        
    if weakest_topic and weakest_val < 60:
        insights.append(f"{weakest_topic} activities may need more practice. 🧩")
    else:
        insights.append("Your child is showing wonderful mastery across all active topics. 🏆")
        
    # Check sessions attention trend
    recent_sessions = LearningSession.query.filter_by(child_id=child_id).order_by(LearningSession.session_date.desc()).limit(5).all()
    if len(recent_sessions) >= 3:
        avg_attn = sum(s.average_attention for s in recent_sessions) / len(recent_sessions)
        if avg_attn >= 75:
            insights.append("Engagement has improved over recent sessions. 🧠")
        else:
            insights.append("Your child is maintaining good focus and interest during play. 👀")
    else:
        insights.append("Start more play sessions to unlock deeper focus and learning insights! ⏱️")

    return jsonify({
        "child_id": child_id,
        "overall_mastery": overall_mastery,
        "accuracy": accuracy,
        "session_count": session_count,
        "questions_completed": total_attempts,
        "current_streak": streak,
        "topic_progress": {
            "Colours": colours_mastery,
            "Shapes": shapes_mastery,
            "Social Recognition": social_mastery
        },
        "insights": insights
    }), 200


@app.route("/api/parent/sessions/<child_id>", methods=["GET"])
@login_required
def get_parent_child_sessions(child_id):
    from auth import User, ParentChildMap, LearningSession
    
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "parent":
        return jsonify({"error": "Unauthorized"}), 403

    child_id = child_id.strip().upper()
    
    # Verify child is linked to this parent
    link = ParentChildMap.query.filter_by(parent_user_id=user.id, child_id=child_id).first()
    if not link:
        return jsonify({"error": "Unauthorized or child not linked to you."}), 403

    sessions = LearningSession.query.filter_by(child_id=child_id).order_by(LearningSession.session_date.desc()).all()
    
    return jsonify([s.to_dict() for s in sessions]), 200


@app.route("/api/parent/badges/<child_id>", methods=["GET"])
@login_required
def get_parent_child_badges(child_id):
    from auth import User, ParentChildMap, LearningSession
    from question_engine import QuestionAttempt
    from datetime import datetime
    
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "parent":
        return jsonify({"error": "Unauthorized"}), 403

    child_id = child_id.strip().upper()
    
    # Verify child is linked to this parent
    link = ParentChildMap.query.filter_by(parent_user_id=user.id, child_id=child_id).first()
    if not link:
        return jsonify({"error": "Unauthorized or child not linked to you."}), 403

    # Calculate badges
    correct_count = QuestionAttempt.query.filter_by(child_id=child_id, is_correct=True).count()
    points = correct_count * 10
    
    attempts_sorted = QuestionAttempt.query.filter_by(child_id=child_id).order_by(QuestionAttempt.timestamp.desc()).all()
    
    # Max streak
    max_streak = 0
    curr_streak = 0
    for a in reversed(attempts_sorted):
        if a.is_correct:
            curr_streak += 1
            if curr_streak > max_streak:
                max_streak = curr_streak
        else:
            curr_streak = 0

    badges = []
    # First Session Completed
    first_session = LearningSession.query.filter_by(child_id=child_id).order_by(LearningSession.session_date.asc()).first()
    if first_session:
        badges.append({
            "name": "First Session Completed",
            "desc": "Completed the very first learning session! 🎉",
            "icon": "⭐",
            "class": "first-session",
            "earned_date": first_session.session_date.strftime("%d %b %Y")
        })

    # Badge earned dates
    colours_m = db.session.query(db.func.max(QuestionAttempt.timestamp)).filter_by(child_id=child_id, is_correct=True).first()
    colours_earned_date = colours_m[0].strftime("%d %b %Y") if colours_m and colours_m[0] else datetime.utcnow().strftime("%d %b %Y")
    
    if points >= 50:
        badges.append({
            "name": "Colour Expert",
            "desc": "Demonstrated excellent knowledge of Colours! 🎨",
            "icon": "🎨",
            "class": "colour-expert",
            "earned_date": colours_earned_date
        })
    if points >= 100:
        badges.append({
            "name": "Shape Master",
            "desc": "Mastered basic geometric shapes! 🔷",
            "icon": "🔷",
            "class": "shape-master",
            "earned_date": colours_earned_date
        })
    if len(attempts_sorted) >= 50:
        badges.append({
            "name": "50 Questions Answered",
            "desc": "Answered 50 questions in the learning system! 🏆",
            "icon": "🏆",
            "class": "questions-50",
            "earned_date": colours_earned_date
        })
    elif correct_count >= 5:
        badges.append({
            "name": "Active Learner",
            "desc": "Answered multiple questions correctly! 🌟",
            "icon": "🌟",
            "class": "active-learner",
            "earned_date": colours_earned_date
        })

    return jsonify(badges), 200


# ── Question API Endpoints ─────────────────────────────────────────────────────

@app.route("/api/question/next", methods=["GET"])
@login_required
def get_next_question():
    """Use Thompson Sampling to select the best next question for the child."""
    from question_engine import Question as QModel

    child_id = session.get("child_id")
    if not child_id:
        return jsonify({"error": "No child profile linked to this session."}), 400

    current_question_id = request.args.get("current_question_id")

    # Retrieve and manage served questions list
    served_ids = session.get("served_question_ids", [])
    if served_ids is None:
        served_ids = []

    # Read live emotion and attention from camera state
    with _lock:
        emotion = state.get("fused_emotion", "Neutral")
        attention = state.get("attention", 50)

    from config import ADAPTIVE_POLICY_MODE, ENABLE_EXPERIMENTAL_ADAPTATION

    print(f"[DEBUG] Requesting next question. Exclude current_question_id: {current_question_id}")
    if ENABLE_EXPERIMENTAL_ADAPTATION and ADAPTIVE_POLICY_MODE == "mastery_constrained_thompson":
        question = select_next_question_experimental(
            child_id, current_question_id=current_question_id, served_question_ids=served_ids
        )
    else:
        question = select_next_question(
            child_id, emotion=emotion, attention=attention,
            current_question_id=current_question_id, served_question_ids=served_ids
        )

    if question:
        if question.question_id not in served_ids:
            served_ids.append(question.question_id)
        session["served_question_ids"] = served_ids
        session.modified = True
    else:
        # If pool was reset (cleared in-place), save cleared list to session
        session["served_question_ids"] = served_ids
        session.modified = True

    # Temporary logs for debugging pipeline
    total_q = QModel.query.count()
    print(f"[DEBUG] Backend question count: {total_q}")
    if question:
        print(f"[DEBUG] Selected Question ID: {question.question_id}")
        try:
            print(f"[DEBUG] API Response: {question.to_dict()}")
        except Exception:
            try:
                import json
                print(f"[DEBUG] API Response: {json.dumps(question.to_dict(), ensure_ascii=True)}")
            except Exception:
                pass
    else:
        print("[DEBUG] No question selected (empty bank or fallback failed)")

    if not question:
        return jsonify({"error": "No questions available."}), 404

    return jsonify(question.to_dict()), 200


@app.route("/api/question/submit", methods=["POST"])
@login_required
def submit_question_answer():
    """Evaluate answer, update BKT, calculate reward, log attempt."""
    from question_engine import (
        Question as QModel, QuestionAttempt, ChildMastery
    )
    import json

    child_id = session.get("child_id")
    if not child_id:
        return jsonify({"error": "No child profile linked to this session."}), 400

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body."}), 400

    question_id = data.get("question_id")
    selected_answer = data.get("selected_answer", "").strip()
    response_time_ms = data.get("response_time_ms", 0)

    print(f"[DEBUG] Question submitted: {question_id} (Answer: '{selected_answer}')")

    if not question_id or not selected_answer:
        return jsonify({"error": "question_id and selected_answer are required."}), 400

    question = db.session.get(QModel, question_id)
    if not question:
        return jsonify({"error": "Question not found."}), 404

    is_correct = selected_answer == question.correct_answer

    # Read live state for reward calculation
    with _lock:
        emotion = state.get("fused_emotion", "Neutral")
        attention = state.get("attention", 50)

    from config import (
        BANDIT_REWARD_MODE, ENABLE_EXPERIMENTAL_ADAPTATION,
        ENABLE_EXPERIMENTAL_ENGAGEMENT, ENGAGEMENT_EMA_ALPHA, ENGAGEMENT_MODE,
    )

    if ENABLE_EXPERIMENTAL_ADAPTATION and BANDIT_REWARD_MODE == "binary_correctness":
        reward = calculate_experimental_reward(is_correct)
    else:
        reward = calculate_reward(
            is_correct, attention, emotion,
            response_time_ms, question.estimated_time
        )

    # Log attempt
    attempt = QuestionAttempt(
        child_id=child_id,
        question_id=question_id,
        selected_answer=selected_answer,
        is_correct=is_correct,
        response_time=response_time_ms,
        reward=reward,
    )
    db.session.add(attempt)
    db.session.commit()
    print(f"[DEBUG] Attempt stored in database.")

    # Update rolling task and interaction signals used by multimodal fusion.
    recent_attempts = QuestionAttempt.query.filter_by(child_id=child_id).order_by(
        QuestionAttempt.timestamp.desc()
    ).limit(10).all()
    accuracy = (sum(bool(item.is_correct) for item in recent_attempts)
                / len(recent_attempts) * 100) if recent_attempts else None
    pace_score = response_time_score(response_time_ms, question.estimated_time)
    with _lock:
        state["task_accuracy"] = accuracy
        state["response_time_score"] = pace_score
        state["interaction_score"] = 100  # learner submitted an answer event
        state["interaction_observed_at"] = time.time()
        if ENABLE_EXPERIMENTAL_ENGAGEMENT and ENGAGEMENT_MODE == "canonical_non_penalizing":
            eng_res = estimate_engagement_canonical(
                face_available=bool(state.get("face_detected", False)),
                face_emotion=state.get("emotion"),
                face_confidence=state.get("confidence", 0.0) / 100.0,
                voice_available=state.get("voice_observed_at") is not None,
                voice_emotion=state.get("voice_emotion"),
                voice_confidence=state.get("voice_confidence", 0.0) / 100.0,
                gaze_score=state.get("gaze_score"),
                gaze_confidence=state.get("gaze_confidence", 0.0),
                task_accuracy=accuracy,
                response_time_score_val=pace_score,
                interaction_score=100,
                interaction_timestamp=time.time(),
            )
            if eng_res["available"] and eng_res["engagement_score"] is not None:
                smoothed = _engagement_smoother.update(eng_res["engagement_score"], session_id=str(child_id))
                pct = round((smoothed if smoothed is not None else eng_res["engagement_score"]) * 100)
                state["attention"] = pct
                state["engagement"] = "engaged" if pct >= 50 else "disengaged"
                state["engagement_features"] = eng_res["observed_signals"]
                state["engagement_level"] = eng_res["engagement_level"]
                state["evidence_coverage"] = eng_res["evidence_coverage"]
            else:
                state["engagement"] = "Unknown"
                state["engagement_level"] = "Unknown"
                state["evidence_coverage"] = eng_res["evidence_coverage"]
        else:
            current_score, features = engagement_score(
                face_emotion=state.get("emotion"),
                face_confidence=state.get("confidence", 0.0) / 100.0,
                voice_emotion=state.get("voice_emotion"),
                voice_confidence=state.get("voice_confidence", 0.0) / 100.0,
                gaze_score=state.get("gaze_score"),
                gaze_confidence=state.get("gaze_confidence", 0.0),
                task_accuracy=accuracy,
                response_time_score=pace_score,
                interaction_score=100,
            )
            if current_score is not None:
                state["attention"] = current_score
                state["engagement"] = "engaged" if current_score >= 50 else "disengaged"
                state["engagement_features"] = features

    # Update BKT
    mastery_record = update_bkt(child_id, question.topic, is_correct)

    # Update shared state points/streak/mastery
    with _lock:
        if is_correct:
            state["points"] = state.get("points", 0) + 10
            state["streak"] = state.get("streak", 0) + 1
        else:
            state["streak"] = 0

        # Overall mastery = average of all topic masteries
        all_mastery = ChildMastery.query.filter_by(child_id=child_id).all()
        if all_mastery:
            avg_mastery = sum(m.p_know for m in all_mastery) / len(all_mastery)
            state["mastery"] = round(avg_mastery * 100)

        points = state["points"]
        streak = state["streak"]
        mastery_pct = state.get("mastery", 0)

    response_payload = {
        "success":        True,
        "correct":        is_correct,
        "is_correct":     is_correct,
        "correct_answer": question.correct_answer,
        "reward":         round(reward, 2),
        "topic":          question.topic,
        "topic_mastery":  round(mastery_record.p_know * 100, 1),
        "points":         points,
        "streak":         streak,
        "mastery":        {
            "topic":         question.topic,
            "topic_mastery": round(mastery_record.p_know * 100, 1),
            "mastery_pct":   mastery_pct,
        }
    }
    try:
        print(f"[DEBUG] Submit response payload: {response_payload}")
    except Exception:
        try:
            import json
            print(f"[DEBUG] Submit response payload: {json.dumps(response_payload, ensure_ascii=True)}")
        except Exception:
            pass

    return jsonify(response_payload), 200


@app.route("/api/questions/topic/<topic>", methods=["GET"])
@login_required
def get_questions_by_topic(topic):
    """Return all questions for a specific topic."""
    from question_engine import Question as QModel
    # Query case-insensitively or match topic directly
    questions = QModel.query.filter(QModel.topic.like(topic)).all()
    return jsonify([q.to_dict() for q in questions]), 200


@app.route("/api/mastery", methods=["GET"])
@login_required
def get_mastery():
    """Return per-topic mastery percentages for the logged-in child."""
    from question_engine import ChildMastery

    child_id = session.get("child_id")
    if not child_id:
        return jsonify({"error": "No child profile linked."}), 400

    records = ChildMastery.query.filter_by(child_id=child_id).all()
    result = {}
    for m in records:
        result[m.topic] = m.to_dict()

    return jsonify(result), 200


def seed_mock_sessions_and_attempts(_db):
    from auth import LearningSession, ChildProfile
    from question_engine import Question, QuestionAttempt, ChildMastery
    from datetime import datetime, timedelta

    # Check if sessions exist
    if LearningSession.query.count() > 0:
        print("[INFO] Learning sessions table already seeded. Skipping.")
        return

    print("[INFO] Seeding mock sessions and attempts...")

    # Check if we have children in the database
    children = ChildProfile.query.all()
    if not children:
        print("[WARNING] No children profiles to seed sessions for.")
        return

    # Standard questions list to use for mock attempts
    questions = Question.query.all()
    if not questions:
        print("[WARNING] No questions seeded yet. Cannot seed attempts.")
        return

    for child in children:
        cid = child.child_id

        # We will create 3 sessions for each child, dating back 3 days, 2 days, 1 day
        sessions_info = [
            {
                "days_ago": 3,
                "duration": 180,
                "q_answered": 5,
                "correct": 3,
                "dominant_emotion": "Neutral",
                "avg_attention": 62,
                "mastery": 25,
                "topics": ["Colours", "Colours", "Shapes", "Shapes", "Social Recognition"]
            },
            {
                "days_ago": 2,
                "duration": 240,
                "q_answered": 8,
                "correct": 5,
                "dominant_emotion": "Happy",
                "avg_attention": 72,
                "mastery": 48,
                "topics": ["Colours", "Shapes", "Shapes", "Social Recognition", "Social Recognition", "Colours", "Shapes", "Colours"]
            },
            {
                "days_ago": 1,
                "duration": 300,
                "q_answered": 10,
                "correct": 8,
                "dominant_emotion": "Happy",
                "avg_attention": 84,
                "mastery": 70,
                "topics": ["Colours", "Colours", "Shapes", "Shapes", "Social Recognition", "Social Recognition", "Colours", "Shapes", "Social Recognition", "Colours"]
            }
        ]

        for s in sessions_info:
            session_date = datetime.utcnow() - timedelta(days=s["days_ago"])

            # Create session
            ls = LearningSession(
                child_id=cid,
                session_date=session_date,
                duration=s["duration"],
                questions_answered=s["q_answered"],
                correct_answers=s["correct"],
                accuracy=round((s["correct"] / s["q_answered"]) * 100, 1),
                dominant_emotion=s["dominant_emotion"],
                average_attention=s["avg_attention"],
                overall_mastery=s["mastery"]
            )
            _db.session.add(ls)
            _db.session.flush()

            # Create corresponding question attempts
            correct_left = s["correct"]
            for i in range(s["q_answered"]):
                # Pick a question for the topic
                topic = s["topics"][i % len(s["topics"])]
                q_candidates = [q for q in questions if q.topic == topic]
                q = q_candidates[i % len(q_candidates)] if q_candidates else questions[i % len(questions)]

                is_correct = False
                if correct_left > 0:
                    is_correct = True
                    correct_left -= 1

                attempt = QuestionAttempt(
                    child_id=cid,
                    question_id=q.question_id,
                    selected_answer=q.correct_answer if is_correct else "Incorrect Option",
                    is_correct=is_correct,
                    response_time=5000 + (i * 1000),
                    reward=1.0 if is_correct else 0.0,
                    timestamp=session_date + timedelta(seconds=i * 20)
                )
                _db.session.add(attempt)

        # Also seed/update ChildMastery for this child to match the latest status
        topics_list = ["Colours", "Shapes", "Social Recognition"]
        masteries = [0.75, 0.65, 0.42] if cid == "ASD001" else [0.90, 0.85, 0.50]
        for t_idx, topic in enumerate(topics_list):
            m = ChildMastery.query.filter_by(child_id=cid, topic=topic).first()
            if not m:
                m = ChildMastery(
                    child_id=cid,
                    topic=topic,
                    p_know=masteries[t_idx],
                    p_transit=0.1,
                    p_slip=0.1,
                    p_guess=0.25,
                    total_attempts=23,
                    correct_count=16 if cid == "ASD001" else 20
                )
                _db.session.add(m)
            else:
                m.p_know = masteries[t_idx]

    _db.session.commit()
    print("[INFO] Mock sessions and attempts seeded successfully.")


# ── Enhanced Dashboard Analytics, Teacher Notes, Question Bank & Reports ──────

def _csv_safe(val):
    s = "" if val is None else str(val)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _parse_date_cutoff(range_str):
    from datetime import datetime, timedelta
    r = (range_str or "all").strip().lower()
    now = datetime.utcnow()
    if r == "daily":
        return now - timedelta(days=1)
    if r == "weekly":
        return now - timedelta(days=7)
    if r == "monthly":
        return now - timedelta(days=30)
    return None


def _build_child_analytics(child_id, range_str="all"):
    from auth import LearningSession
    from question_engine import Question, QuestionAttempt, ChildMastery

    cutoff = _parse_date_cutoff(range_str)
    s_q = LearningSession.query.filter_by(child_id=child_id)
    a_q = db.session.query(QuestionAttempt, Question).join(
        Question, QuestionAttempt.question_id == Question.question_id
    ).filter(QuestionAttempt.child_id == child_id)
    if cutoff is not None:
        s_q = s_q.filter(LearningSession.session_date >= cutoff)
        a_q = a_q.filter(QuestionAttempt.timestamp >= cutoff)

    sessions = s_q.order_by(LearningSession.session_date.asc()).all()
    attempts_with_q = a_q.order_by(QuestionAttempt.timestamp.asc()).all()

    total_q = len(attempts_with_q)
    correct_q = sum(1 for a, _ in attempts_with_q if a.is_correct)
    accuracy = round((correct_q / total_q) * 100, 1) if total_q > 0 else None
    total_duration_sec = sum(int(s.duration or 0) for s in sessions)

    diff_counts = {"Easy": 0, "Medium": 0, "Hard": 0}
    for _, q in attempts_with_q:
        lbl = {1: "Easy", 2: "Medium", 3: "Hard"}.get(q.difficulty, "Easy")
        diff_counts[lbl] += 1

    mastery_rows = ChildMastery.query.filter_by(child_id=child_id).all()
    topic_mastery = {m.topic: round(m.p_know * 100) for m in mastery_rows}

    observations = []
    if len(sessions) > 0:
        observations.append(f"Completed {len(sessions)} learning session(s) in the selected period.")
    if total_q > 0 and accuracy is not None:
        observations.append(f"Answered {correct_q} of {total_q} questions correctly ({accuracy}%).")
    if topic_mastery:
        lowest_t = min(topic_mastery, key=topic_mastery.get)
        observations.append(f"{lowest_t} currently has the lowest estimated mastery ({topic_mastery[lowest_t]}%).")

    attn_vals = [s.average_attention for s in sessions if s.average_attention is not None and s.average_attention > 0]
    engagement_summary = {
        "available": len(attn_vals) > 0,
        "mean_estimated_participation": round(sum(attn_vals) / len(attn_vals), 1) if attn_vals else None,
        "label": "Estimated participation indicators (unvalidated engineering metric)" if attn_vals else "Insufficient observation data",
    }

    return {
        "child_id": child_id,
        "range": range_str,
        "session_count": len(sessions),
        "total_duration_sec": total_duration_sec,
        "questions_answered": total_q,
        "correct_answers": correct_q,
        "accuracy": accuracy,
        "difficulty_counts": diff_counts,
        "topic_mastery": topic_mastery,
        "sessions": [s.to_dict() for s in sessions],
        "engagement_summary": engagement_summary,
        "observations": observations,
    }


@app.route("/api/parent/analytics/<child_id>", methods=["GET"])
@login_required
def get_parent_analytics_filtered(child_id):
    from auth import User, ParentChildMap
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "parent":
        return jsonify({"error": "Unauthorized"}), 403
    child_id = child_id.strip().upper()
    if not ParentChildMap.query.filter_by(parent_user_id=user.id, child_id=child_id).first():
        return jsonify({"error": "Unauthorized or child not linked to you."}), 403
    range_str = request.args.get("range", "all")
    return jsonify(_build_child_analytics(child_id, range_str)), 200


@app.route("/api/parent/report/<child_id>/csv", methods=["GET"])
@app.route("/api/teacher/report/<child_id>/csv", methods=["GET"])
@login_required
def export_child_report_csv(child_id):
    import csv
    import io
    from flask import Response
    from auth import User, ParentChildMap, TeacherChildMap

    user = db.session.get(User, session.get("user_id"))
    child_id = child_id.strip().upper()
    if not user:
        return jsonify({"error": "Unauthorized"}), 403
    if user.role == "parent":
        if not ParentChildMap.query.filter_by(parent_user_id=user.id, child_id=child_id).first():
            return jsonify({"error": "Unauthorized"}), 403
    elif user.role == "teacher":
        if not TeacherChildMap.query.filter_by(teacher_user_id=user.id, child_id=child_id).first():
            return jsonify({"error": "Unauthorized"}), 403
    else:
        return jsonify({"error": "Unauthorized"}), 403

    range_str = request.args.get("range", "all")
    data = _build_child_analytics(child_id, range_str)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["child_id", "range", "session_date", "duration_sec", "questions_answered", "correct_answers", "accuracy_pct", "overall_mastery_pct"])
    for s in data["sessions"]:
        w.writerow([
            _csv_safe(child_id),
            _csv_safe(range_str),
            _csv_safe(s.get("session_date")),
            s.get("duration", 0),
            s.get("questions_answered", 0),
            s.get("correct_answers", 0),
            s.get("accuracy", 0),
            s.get("overall_mastery", 0),
        ])
    return Response(
        buf.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename=learnadapt_{child_id}_{range_str}.csv"},
    )


@app.route("/api/teacher/notes/<child_id>", methods=["GET", "POST"])
@login_required
def handle_teacher_notes(child_id):
    from auth import User, TeacherChildMap, TeacherNote
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return jsonify({"error": "Unauthorized"}), 403
    child_id = child_id.strip().upper()
    if not TeacherChildMap.query.filter_by(teacher_user_id=user.id, child_id=child_id).first():
        return jsonify({"error": "Unauthorized or child not assigned to you."}), 403

    if request.method == "GET":
        notes = TeacherNote.query.filter_by(teacher_user_id=user.id, child_id=child_id).order_by(TeacherNote.created_at.desc()).all()
        return jsonify([n.to_dict() for n in notes]), 200

    body = request.get_json(silent=True) or {}
    text = (body.get("note_text") or "").strip()
    if not text:
        return jsonify({"error": "note_text is required"}), 400
    note = TeacherNote(teacher_user_id=user.id, child_id=child_id, note_text=text)
    db.session.add(note)
    db.session.commit()
    return jsonify(note.to_dict()), 201


@app.route("/api/teacher/notes/<child_id>/<int:note_id>", methods=["PUT", "DELETE"])
@login_required
def modify_teacher_note(child_id, note_id):
    from auth import User, TeacherNote
    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return jsonify({"error": "Unauthorized"}), 403
    note = TeacherNote.query.filter_by(id=note_id, teacher_user_id=user.id, child_id=child_id.strip().upper()).first()
    if not note:
        return jsonify({"error": "Note not found or unauthorized"}), 404
    if request.method == "DELETE":
        db.session.delete(note)
        db.session.commit()
        return jsonify({"success": True}), 200
    body = request.get_json(silent=True) or {}
    text = (body.get("note_text") or "").strip()
    if not text:
        return jsonify({"error": "note_text is required"}), 400
    note.note_text = text
    db.session.commit()
    return jsonify(note.to_dict()), 200


@app.route("/api/teacher/topic-analytics", methods=["GET"])
@login_required
def get_teacher_topic_analytics():
    from auth import User, ChildProfile, TeacherChildMap
    from question_engine import Question, QuestionAttempt, ChildMastery, TOPICS

    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return jsonify({"error": "Unauthorized"}), 403
    assigned = db.session.query(ChildProfile).join(
        TeacherChildMap, ChildProfile.child_id == TeacherChildMap.child_id
    ).filter(TeacherChildMap.teacher_user_id == user.id).all()
    child_ids = [c.child_id for c in assigned]
    if not child_ids:
        return jsonify({"topics": TOPICS, "heatmap": [], "topic_accuracy": {}, "missed_questions": []}), 200

    heatmap = []
    for c in assigned:
        m_map = {m.topic: round(m.p_know * 100) for m in ChildMastery.query.filter_by(child_id=c.child_id).all()}
        heatmap.append({"child_id": c.child_id, "child_name": c.child_name, "mastery": {t: m_map.get(t) for t in TOPICS}})

    topic_accuracy = {}
    for t in TOPICS:
        tot = db.session.query(QuestionAttempt).join(Question, QuestionAttempt.question_id == Question.question_id).filter(
            QuestionAttempt.child_id.in_(child_ids), Question.topic == t
        ).count()
        ok = db.session.query(QuestionAttempt).join(Question, QuestionAttempt.question_id == Question.question_id).filter(
            QuestionAttempt.child_id.in_(child_ids), Question.topic == t, QuestionAttempt.is_correct == True
        ).count()
        topic_accuracy[t] = round((ok / tot) * 100, 1) if tot > 0 else None

    missed_rows = db.session.query(
        Question.question_id, Question.topic, Question.question_text, db.func.count(QuestionAttempt.attempt_id)
    ).join(QuestionAttempt, Question.question_id == QuestionAttempt.question_id).filter(
        QuestionAttempt.child_id.in_(child_ids), QuestionAttempt.is_correct == False
    ).group_by(Question.question_id, Question.topic, Question.question_text).order_by(
        db.func.count(QuestionAttempt.attempt_id).desc()
    ).limit(5).all()

    return jsonify({
        "topics": TOPICS,
        "heatmap": heatmap,
        "topic_accuracy": topic_accuracy,
        "missed_questions": [
            {"question_id": r[0], "topic": r[1], "question_text": r[2], "miss_count": r[3]}
            for r in missed_rows
        ],
    }), 200


@app.route("/api/teacher/questions", methods=["GET", "POST"])
@login_required
def manage_teacher_questions():
    import json as _json
    import uuid
    from auth import User
    from question_engine import Question, TOPICS

    user = db.session.get(User, session.get("user_id"))
    if not user or user.role != "teacher":
        return jsonify({"error": "Unauthorized"}), 403

    if request.method == "GET":
        topic_f = (request.args.get("topic") or "").strip()
        q_str = (request.args.get("q") or "").strip().lower()
        query = Question.query
        if topic_f in TOPICS:
            query = query.filter(Question.topic == topic_f)
        items = [q.to_dict() for q in query.order_by(Question.topic, Question.difficulty).all()]
        if q_str:
            items = [it for it in items if q_str in it["question_text"].lower() or q_str in it["question_id"].lower()]
        return jsonify(items), 200

    body = request.get_json(silent=True) or {}
    topic = body.get("topic")
    difficulty = int(body.get("difficulty", 1))
    q_text = (body.get("question_text") or "").strip()
    options = body.get("options") or []
    correct_ans = (body.get("correct_answer") or "").strip()
    if topic not in TOPICS or difficulty not in (1, 2, 3) or not q_text or not isinstance(options, list) or len(options) < 2 or correct_ans not in options:
        return jsonify({"error": "Invalid question payload"}), 400
    qid = f"custom_{uuid.uuid4().hex[:8]}"
    new_q = Question(
        question_id=qid,
        topic=topic,
        difficulty=difficulty,
        question_type="teacher_custom",
        question_text=q_text,
        options=_json.dumps(options),
        correct_answer=correct_ans,
        sensory_load=body.get("sensory_load", "low"),
        estimated_time=int(body.get("estimated_time", 12)),
        emoji=body.get("emoji", "📘"),
    )
    db.session.add(new_q)
    db.session.commit()
    return jsonify(new_q.to_dict()), 201


if __name__ == "__main__":
    # Create auth tables on first run
    # (init_question_engine already called at module level — no need to repeat)
    with app.app_context():
        db.create_all()
        from auth import run_migrations
        run_migrations(db)
        print("[INFO] Auth database ready (users.db)")

        # Seed questions if table is empty
        seed_questions(db)
        print("[INFO] Question engine ready")

        # Seed mock sessions/attempts if empty
        seed_mock_sessions_and_attempts(db)

    print("=" * 55)
    print("  ASD Adaptive Learning System — Optimized Backend")
    print("  Open http://127.0.0.1:5000 in your browser")
    print("=" * 55)
    app.run(debug=False, use_reloader=False, port=5000, threaded=True)
