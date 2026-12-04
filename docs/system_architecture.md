# System Architecture (Experiment L Production)

## 1. Dual-Pathway Architecture (Academic vs. Contextual)

```mermaid
flowchart LR
    Cam["Webcam Frame"] --> F2["F2 Residual CNN (CPU)"]
    Mic["Microphone Audio"] --> H3["H3 Wav2Vec2 (CUDA/CPU)"]
    F2 --> I4["I4 Confidence-Weighted Fusion"]
    H3 --> I4
    I4 --> Eng["Canonical Non-Penalizing Engagement + EMA (alpha=0.35)"]
    Eng --> UI["Contextual Indicators & Dashboards"]

    Ans["Student Answer Submission"] --> BKT["Bayesian Knowledge Tracing (update_bkt)"]
    Ans --> Rew["Binary Academic Reward (1.0 / 0.0)"]
    BKT --> Elig["Mastery-Based Eligibility & Difficulty"]
    Rew --> TS["Thompson Sampling (Beta-Bernoulli)"]
    Elig --> TS
    TS --> Q["Next Question Selection"]
    Q --> DB["SQLite (QuestionAttempt, ChildMastery, LearningSession)"]
    DB --> Dash["Student / Parent / Teacher Dashboards"]
```

## 2. Database Entity-Relationship Overview

```mermaid
erDiagram
    users ||--o{ child_profiles : owns
    users ||--o{ parent_child_map : links
    users ||--o{ teacher_child_map : assigns
    child_profiles ||--o{ question_attempts : submits
    questions ||--o{ question_attempts : referenced_by
    child_profiles ||--o{ child_mastery : tracks
    child_profiles ||--o{ learning_sessions : logs
    child_profiles ||--o{ emotion_logs : records
```
