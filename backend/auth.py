"""
Authentication Blueprint — ASD Adaptive Learning System
=========================================================
Provides:
  - User model (SQLAlchemy) with bcrypt password hashing
  - POST /register  → create new user
  - POST /login     → validate credentials, set session
  - GET  /logout    → clear session, redirect to login
  - GET  /me        → return current user info (JSON)
  - login_required  → decorator to protect routes
"""

from functools import wraps
from flask import Blueprint, request, jsonify, session, redirect, url_for

# These will be initialised by init_auth() called from app.py
db     = None
bcrypt = None
User   = None
ChildProfile = None
ParentChildMap = None
TeacherChildMap = None
LearningSession = None
EmotionLog = None
TeacherNote = None

auth_bp = Blueprint("auth", __name__)


# ── User Model ────────────────────────────────────────────────────────────────

def _get_user_model():
    """Returns the User model class.  Defined as a function so the model
    is created *after* db has been set by init_auth()."""

    class User(db.Model):
        __tablename__ = "users"
        id       = db.Column(db.Integer, primary_key=True)
        username = db.Column(db.String(80), unique=True, nullable=False)
        password = db.Column(db.String(200), nullable=False)   # bcrypt hash
        role     = db.Column(db.String(20), nullable=False, default="child")  # 'child', 'parent', 'teacher'

        def __repr__(self):
            return f"<User {self.username}>"

    return User


def _init_other_models():
    """Initialises additional models for child profile, parent linking and teacher assignments."""
    global ChildProfile, ParentChildMap, TeacherChildMap, LearningSession, EmotionLog, TeacherNote
    from datetime import datetime

    class ChildProfileModel(db.Model):
        __tablename__ = "child_profiles"
        child_id            = db.Column(db.String(20), primary_key=True, unique=True)
        user_id             = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
        child_name          = db.Column(db.String(80), nullable=False)
        age                 = db.Column(db.Integer, nullable=False)
        sensory_sensitivity = db.Column(db.String(50), nullable=False)
        preferred_modality  = db.Column(db.String(50), nullable=False)
        created_at          = db.Column(db.DateTime, default=datetime.utcnow)

        def to_dict(self):
            return {
                "child_id": self.child_id,
                "user_id": self.user_id,
                "child_name": self.child_name,
                "age": self.age,
                "sensory_sensitivity": self.sensory_sensitivity,
                "preferred_modality": self.preferred_modality,
                "created_at": self.created_at.isoformat() if self.created_at else None
            }

    class ParentChildMapModel(db.Model):
        __tablename__ = "parent_child_map"
        id             = db.Column(db.Integer, primary_key=True)
        parent_user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
        child_id       = db.Column(db.String(20), db.ForeignKey("child_profiles.child_id"), nullable=False)
        linked_at      = db.Column(db.DateTime, default=datetime.utcnow)

    class TeacherChildMapModel(db.Model):
        __tablename__ = "teacher_child_map"
        id              = db.Column(db.Integer, primary_key=True)
        teacher_user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
        child_id        = db.Column(db.String(20), db.ForeignKey("child_profiles.child_id"), nullable=False)
        assigned_at     = db.Column(db.DateTime, default=datetime.utcnow)

    class LearningSessionModel(db.Model):
        __tablename__ = "learning_sessions"
        id                  = db.Column(db.Integer, primary_key=True)
        child_id            = db.Column(db.String(20), db.ForeignKey("child_profiles.child_id"), nullable=False)
        session_date        = db.Column(db.DateTime, default=datetime.utcnow)
        duration            = db.Column(db.Integer, default=0)
        questions_answered  = db.Column(db.Integer, default=0)
        correct_answers     = db.Column(db.Integer, default=0)
        accuracy            = db.Column(db.Float, default=0.0)
        dominant_emotion    = db.Column(db.String(50), default="Neutral")
        average_attention   = db.Column(db.Integer, default=0)
        overall_mastery     = db.Column(db.Integer, default=0)

        def to_dict(self):
            return {
                "id": self.id,
                "child_id": self.child_id,
                "session_date": self.session_date.isoformat() if self.session_date else None,
                "duration": self.duration,
                "questions_answered": self.questions_answered,
                "correct_answers": self.correct_answers,
                "accuracy": self.accuracy,
                "dominant_emotion": self.dominant_emotion,
                "average_attention": self.average_attention,
                "overall_mastery": self.overall_mastery
            }

    class EmotionLogModel(db.Model):
        __tablename__ = "emotion_logs"
        id               = db.Column(db.Integer, primary_key=True)
        child_id         = db.Column(db.String(20), db.ForeignKey("child_profiles.child_id"), nullable=False)
        timestamp        = db.Column(db.DateTime, default=datetime.utcnow)
        face_emotion     = db.Column(db.String(20))
        face_confidence  = db.Column(db.Float)
        voice_emotion    = db.Column(db.String(20))
        voice_confidence = db.Column(db.Float)
        fused_emotion    = db.Column(db.String(20))

        def to_dict(self):
            return {
                "id": self.id,
                "child_id": self.child_id,
                "timestamp": self.timestamp.isoformat() if self.timestamp else None,
                "face_emotion": self.face_emotion,
                "face_confidence": self.face_confidence,
                "voice_emotion": self.voice_emotion,
                "voice_confidence": self.voice_confidence,
                "fused_emotion": self.fused_emotion
            }

    class TeacherNoteModel(db.Model):
        __tablename__ = "teacher_notes"
        id              = db.Column(db.Integer, primary_key=True)
        teacher_user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
        child_id        = db.Column(db.String(20), db.ForeignKey("child_profiles.child_id"), nullable=False)
        note_text       = db.Column(db.Text, nullable=False)
        created_at      = db.Column(db.DateTime, default=datetime.utcnow)
        updated_at      = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

        def to_dict(self):
            return {
                "id": self.id,
                "teacher_user_id": self.teacher_user_id,
                "child_id": self.child_id,
                "note_text": self.note_text,
                "created_at": self.created_at.isoformat() if self.created_at else None,
                "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            }

    ChildProfile = ChildProfileModel
    ParentChildMap = ParentChildMapModel
    TeacherChildMap = TeacherChildMapModel
    LearningSession = LearningSessionModel
    EmotionLog = EmotionLogModel
    TeacherNote = TeacherNoteModel


def run_migrations(_db):
    """Safely migrate database to add 'role' to users table if not present."""
    try:
        from sqlalchemy import inspect
        inspector = inspect(_db.engine)
        if "users" in inspector.get_table_names():
            columns = [c["name"] for c in inspector.get_columns("users")]
            if "role" not in columns:
                with _db.engine.begin() as conn:
                    conn.execute(_db.text("ALTER TABLE users ADD COLUMN role VARCHAR(20) NOT NULL DEFAULT 'child'"))
                print("[INFO] DB Migration: Added 'role' column to 'users' table successfully.")
    except Exception as e:
        print(f"[WARNING] Database migration encountered an issue: {e}")


def generate_child_id():
    """Generates a permanent unique Child ID in the format ASD001, ASD002, etc."""
    global ChildProfile
    if not ChildProfile:
        return "ASD001"
    
    all_profiles = ChildProfile.query.all()
    max_num = 0
    for profile in all_profiles:
        cid = profile.child_id
        if cid and cid.startswith("ASD"):
            try:
                num = int(cid[3:])
                if num > max_num:
                    max_num = num
            except ValueError:
                pass
    return f"ASD{max_num + 1:03d}"


def init_auth(app, _db, _bcrypt):
    """Call this from app.py after creating db & bcrypt instances."""
    global db, bcrypt, User
    db     = _db
    bcrypt = _bcrypt
    User   = _get_user_model()
    _init_other_models()
    app.register_blueprint(auth_bp)
    return User



# ── Decorator ─────────────────────────────────────────────────────────────────

def login_required(f):
    """Protect a route — redirects browsers to /login, returns 401 for API/fetch."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            # Detect fetch/XHR/API calls:
            #   - X-Requested-With header (jQuery AJAX, etc.)
            #   - Accept header asking for JSON
            #   - Non-navigational requests (POST, PUT, DELETE)
            is_api = (
                request.headers.get("X-Requested-With", "").lower() == "xmlhttprequest"
                or "application/json" in request.headers.get("Accept", "")
                or request.is_json
                or request.method in ("POST", "PUT", "DELETE")
            )
            if is_api:
                return jsonify({"error": "Unauthorized"}), 401
            return redirect(url_for("auth.login_page"))
        return f(*args, **kwargs)
    return decorated


# ── Page Routes ───────────────────────────────────────────────────────────────

@auth_bp.route("/login")
def login_page():
    """Serve the login page.  If already logged in, go to dashboard."""
    if "user_id" in session:
        return redirect("/")
    from flask import render_template
    return render_template("login.html")


@auth_bp.route("/register_page")
def register_page():
    """Serve the register page."""
    if "user_id" in session:
        return redirect("/")
    from flask import render_template
    return render_template("register.html")


# ── API Routes ────────────────────────────────────────────────────────────────

@auth_bp.route("/register", methods=["POST"])
def register():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Invalid JSON body"}), 400

    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    role     = (data.get("role") or "child").strip().lower()

    # ── Validation ────────────────────────────────────────
    if not username or not password:
        return jsonify({"success": False, "error": "Username and password are required"}), 400

    if len(username) < 3:
        return jsonify({"success": False, "error": "Username must be at least 3 characters"}), 400

    if len(password) < 6:
        return jsonify({"success": False, "error": "Password must be at least 6 characters"}), 400

    if role not in ["child", "parent", "teacher"]:
        return jsonify({"success": False, "error": "Invalid role specified"}), 400

    child_name = ""
    age = 0
    sensory_sensitivity = ""
    preferred_modality = ""

    if role == "child":
        child_name = (data.get("child_name") or "").strip()
        age_val = data.get("age")
        sensory_sensitivity = (data.get("sensory_sensitivity") or "").strip()
        preferred_modality = (data.get("preferred_modality") or "").strip()

        if not child_name or age_val is None or not sensory_sensitivity or not preferred_modality:
            return jsonify({"success": False, "error": "Child's name, age, sensory sensitivity, and preferred modality are required"}), 400

        try:
            age = int(age_val)
            if age <= 0:
                raise ValueError()
        except ValueError:
            return jsonify({"success": False, "error": "Age must be a positive integer"}), 400

    # ── Check if username already taken ───────────────────
    existing = User.query.filter_by(username=username).first()
    if existing:
        return jsonify({"success": False, "error": "Username already taken"}), 409
    # ── Create user ───────────────────────────────────────
    hashed_pw = bcrypt.generate_password_hash(password).decode("utf-8")
    new_user  = User(username=username, password=hashed_pw, role=role)
    db.session.add(new_user)
    db.session.flush()  # Obtain new_user.id before committing

    child_id = None
    if role == "child":
        child_id = generate_child_id()
        new_profile = ChildProfile(
            child_id=child_id,
            user_id=new_user.id,
            child_name=child_name,
            age=age,
            sensory_sensitivity=sensory_sensitivity,
            preferred_modality=preferred_modality
        )
        db.session.add(new_profile)

    db.session.commit()

    resp = {"success": True, "message": f"User '{username}' registered successfully as {role}"}
    if child_id:
        resp["child_id"] = child_id

    return jsonify(resp), 201


@auth_bp.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Invalid JSON body"}), 400

    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    selected_role = (data.get("role") or "").strip().lower()

    if not username or not password:
        return jsonify({"success": False, "error": "Username and password are required"}), 400

    user = User.query.filter_by(username=username).first()
    if not user or not bcrypt.check_password_hash(user.password, password):
        return jsonify({"success": False, "error": "Invalid username or password"}), 401

    # ── Validate role if provided ─────────────────────────
    if selected_role and selected_role != user.role:
        return jsonify({
            "success": False,
            "error": f"Role mismatch. Your account is registered as a {user.role}."
        }), 403

    # ── Set session ───────────────────────────────────────
    session["user_id"]  = user.id
    session["username"] = user.username
    session["role"]     = user.role

    # Store child_id in session for child users
    child_id = None
    if user.role == "child":
        profile = ChildProfile.query.filter_by(user_id=user.id).first() if ChildProfile else None
        if profile:
            child_id = profile.child_id
            session["child_id"] = child_id

    return jsonify({
        "success":  True,
        "message":  "Login successful",
        "username": user.username,
        "role":     user.role,
        "child_id": child_id,
    })


@auth_bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login_page"))


@auth_bp.route("/me")
def me():
    """Return current logged-in user info, or 401."""
    if "user_id" not in session:
        return jsonify({"logged_in": False}), 401
    
    user = db.session.get(User, session["user_id"])
    if not user:
        session.clear()
        return jsonify({"logged_in": False}), 401

    return jsonify({
        "logged_in": True,
        "user_id":   user.id,
        "username":  user.username,
        "role":      user.role
    })
