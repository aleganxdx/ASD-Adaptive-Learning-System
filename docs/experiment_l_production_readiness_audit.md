# Experiment L: Production Readiness Audit (Phase L0)

## 1. Current Production Configuration (Pre-Promotion Baseline)
- **Frontend**: Flask server-rendered HTML templates (`templates/`: `index.html`, `login.html`, `register.html`, `parent_dashboard.html`, `teacher_dashboard.html`) + static CSS/JS (`static/`). No React/Vite frontend.
- **Backend**: `backend/app.py` + SQLite/SQLAlchemy + `flask_bcrypt` (`SECRET_KEY` in `backend/config.py`).
- **Facial Model (`MODEL_PATH`)**: `model/emotion_model.h5`
- **Voice Model (`VOICE_MODEL_PATH`)**: `superb/wav2vec2-base-superb-er` (`VOICE_DEVICE = "auto"`)
- **Fusion (`ENABLE_EXPERIMENTAL_FUSION`)**: `False` (legacy categorical `fuse_emotion()`).
- **Engagement (`ENABLE_EXPERIMENTAL_ENGAGEMENT`)**: `False` (`ENGAGEMENT_MODE = "heuristic"`).
- **Adaptation (`ENABLE_EXPERIMENTAL_ADAPTATION`)**: `False` (`BKT_PARAMETER_MODE = "production"`, `BANDIT_REWARD_MODE = "legacy"`, `ADAPTIVE_POLICY_MODE = "production"`).

---

## 2. Candidate Checkpoints & Verified Results
| Component | Candidate Path | SHA-256 | Verified Metric & Scope |
|---|---|---|---|
| **F2 Facial** | `model/experiment_f/joint_fer_kdef_75_25/best_model.h5` | `5f332d5a9233af6b926a71a8a1e68d72acd218519ba63746f990d3cca183a782` | FER2013 `74.31%` (dev test), KDEF `93.73%` (dev benchmark), JAFFE DNN `60.66%` (external) |
| **H3 Vocal** | `model/experiment_h/h3_wav2vec2_joint_crema_ravdess/model.safetensors` | `15aaf9c0c9de63c9726e9baa6274d6b817bf1d4cb0ebfc1c6f3c56adae0bc896` | CREMA-D `79.59%` (18 held-out spk), RAVDESS `79.76%` (6 held-out spk) |
| **I4 Fusion** | `backend/multimodal.py:fuse_canonical_emotions` | — | Paired CREMA-D `82.27%`, Macro-F1 `0.8206` (dev eval, `+2.68 pp` over H3) |
| **Canonical Engagement** | `backend/multimodal.py:estimate_engagement_canonical` | — | `13/13` behavioural scenarios passed (heuristic; DAiSEE/EngageNet blocked) |
| **BKT & Policy** | `backend/question_engine.py` | — | ASSISTments Skill-BKT `71.57%` / `0.7192` AUROC; stationary TS `0.7767` reward; IRT sim `0.6871` mastery |

---

## 3. Existing Limitations, Risks & Baseline Tests
- **Baseline Tests**: `66/66` (Experiments A–K suite) + `16/16` (parent/teacher dashboard & relationship tests) = `82/82` passing before Experiment L edits.
- **Unresolved Limitations**: Supervised engagement dataset acquisition blocked (DAiSEE/EngageNet); physical webcam/mic smoke tests pending interactive adult run; `camera.py` uses a single global `state` dict for live webcam streaming; `SECRET_KEY` has a dev fallback in `config.py` (must be overridden via env in production).
- **Disk & Hardware**: `175+ GB` free, `16` logical CPUs, `7.69 GB` RAM, `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM).
