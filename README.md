# ASD Adaptive Learning System

A multimodal, non-punitive adaptive learning web application built with **Flask**, **SQLAlchemy**, **TensorFlow**, and **PyTorch/Transformers**. The system separates **academic adaptation** (Bayesian Knowledge Tracing + Mastery-Constrained Thompson Sampling) from **contextual behavioural indicators** (facial expression, vocal expression, multimodal fusion, and non-penalizing engagement estimation).

## System Architecture

```text
Webcam ──────> F2 Residual CNN (CPU) ──────┐
                                           ├──> I4 Confidence-Weighted Fusion ──> Canonical Engagement (EMA α=0.35)
Microphone ──> H3 Wav2Vec2 (CUDA/CPU) ─────┘                                            │
                                                                                        ▼
                                                                             Contextual Dashboard Indicators

Student Answers ──> BKT Mastery Update ──> Mastery-Based Eligibility ──> Thompson Sampling (Binary Reward)
                                                                                │
                                                                                ▼
                                                                  Next Question Selection & Dashboards
```

See [system_architecture.md](docs/system_architecture.md) and [consolidated_experimental_results.md](docs/consolidated_experimental_results.md) for full details.

## Promoted Production Configuration (Experiment L)

| Component | Active Default | Key Measured Benchmark |
|---|---|---|
| Facial Emotion Recognition | **F2** (`model/experiment_f/joint_fer_kdef_75_25/best_model.h5`) | FER2013 `74.31%`, KDEF `93.73%`, JAFFE DNN `60.66%` |
| Vocal Emotion Recognition | **H3** (`model/experiment_h/h3_wav2vec2_joint_crema_ravdess`) | CREMA-D `79.59%`, RAVDESS `79.76%` |
| Multimodal Fusion | **I4** (`confidence_weighted`) | Paired CREMA-D `82.27%`, Macro-F1 `0.8206` |
| Engagement Estimation | Canonical Non-Penalizing + EMA (`alpha=0.35`) | `13/13` behavioural scenarios passed |
| Knowledge Tracing & Bandit | Verified BKT + Mastery-Constrained Thompson Sampling | Binary reward `1.0/0.0`; ASSISTments Skill-BKT `0.7192` AUROC |

## Installation & Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Verify local checkpoints (F2, H3, legacy rollback):
python tools/verify_production_checkpoints.py
```

Copy `.env.example` to `.env` and set a strong `SECRET_KEY` before deployment.

## Running the Application

```powershell
.\start.ps1
# Or directly:
python backend/app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Running Automated Tests

```powershell
python -m pytest tools/test_facial_emotion_model.py tools/test_voice_emotion.py tools/test_multimodal.py tools/test_end_to_end_pipeline.py tools/test_experiment_i_fusion.py tools/test_experiment_j_engagement.py tools/test_experiment_k_bkt.py tools/test_experiment_k_bandit.py tools/test_adaptive_learning_scenarios.py tools/test_experiment_k_integration.py tools/test_bandit_policies.py tools/test_question_repetition.py tools/test_parent_dashboard.py tools/test_teacher_dashboard.py tools/test_relationship_system.py tools/test_experiment_l_production.py -v
```

## Privacy & Research Limitations
- **No Raw Biometric Retention**: Webcam frames and microphone WAV uploads are processed transiently and not stored in the database.
- **Non-Clinical Prototype**: The system does **not** diagnose autism, read internal emotions with certainty, or measure cognitive engagement directly.
- **Supervised Engagement & Learner Outcomes**: Public engagement datasets (DAiSEE, EngageNet) were access-gated, and clinical/educational learner studies remain pending institutional ethics approval.
- **Acknowledgements**: FER2013, KDEF, JAFFE, CREMA-D (`ODbL 1.0`), RAVDESS (`CC-BY-NC-SA 4.0`), `superb/wav2vec2-base-superb-er`, and ASSISTments 2009–2010 Skill Builder.
