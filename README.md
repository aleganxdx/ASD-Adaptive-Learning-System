# ASD Adaptive Learning System

An emotion-aware adaptive learning platform designed to support personalized learning for children with Autism Spectrum Disorder (ASD). The system combines facial emotion recognition, voice emotion analysis, attention estimation, Bayesian Knowledge Tracing, and Thompson Sampling to adapt learning activities to the learner's responses and engagement.

## Key Features

### 1. User Management and Role-Based Access
- Role-based authentication for students, teachers, and parents.
- Child identification and parent-child or teacher-child linking.
- Access-controlled dashboards and student progress information.

### 2. Facial Emotion Recognition
- Real-time webcam-based facial emotion analysis.
- Supports four emotion classes: Angry, Happy, Neutral, and Sad.
- Uses the existing TensorFlow-based emotion recognition model.
- Integrates emotion predictions into the learning and engagement pipeline.

**Current evaluation status:** Happy and Neutral recognition have been observed to work reasonably well during manual testing. Sad and Angry recognition require further improvement and quantitative evaluation.

### 3. Voice Emotion Recognition
- Wav2Vec2-based voice emotion analysis.
- Audio preprocessing and emotion-label mapping.
- Integration with the backend voice emotion API.
- Explicit fallback status to distinguish actual model inference from fallback predictions.
- Validation for empty or invalid audio uploads.
- Unique temporary filenames to reduce conflicts during concurrent uploads.

Real-model inference must be enabled and verified before voice predictions can be considered validated.

### 4. Emotion Fusion and Attention Estimation
- Combines facial and vocal emotion information when both are available.
- Uses confidence-weighted emotion fusion.
- Estimates attention and engagement from webcam observations.
- Provides engagement information to the adaptive learning pipeline.

### 5. Adaptive Question Selection
- Thompson Sampling for adaptive question and learning-activity selection.
- Reward updates based on answer correctness and existing engagement-related reward logic.
- Topic and difficulty selection based on the current learner state and available questions.
- Question repetition prevention and handling of exhausted question pools.

### 6. Bayesian Knowledge Tracing (BKT)
- Tracks estimated mastery of individual learning topics.
- Updates mastery estimates based on student responses.
- Uses learning, guess, and slip parameters in the mastery calculation.
- Stores mastery information for progress tracking.

### 7. Question Engine and Gamification
- Question presentation and answer evaluation.
- Score and streak updates.
- Correct-answer rewards.
- Adaptive progression through available questions.
- Handling of duplicate requests and question-pool exhaustion.

### 8. Teacher Dashboard
- Access to assigned children and their progress information.
- Student performance and session history.
- Learning analytics and progress monitoring.

### 9. Parent Dashboard
- Linked-child progress information.
- Session history and learning progress.
- Access to available badges and achievement information.

### 10. Session Logging and Data Export
- Stores learning sessions, question attempts, mastery estimates, and emotion observations using the existing database schema.
- Collects session timestamps, emotion observations, attention estimates, and engagement information where available.
- Supports session summaries and CSV export.
- Reduces duplicate frontend records caused by frequent polling.

## Technical Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite, JavaScript |
| Backend | Python, Flask, REST APIs |
| Database | SQLite and Flask-SQLAlchemy for the existing application records |
| Facial emotion recognition | TensorFlow, OpenCV |
| Voice emotion recognition | Wav2Vec2, Transformers, PyTorch |
| Audio processing | SoundFile, Librosa |
| Adaptive learning | Thompson Sampling |
| Knowledge tracking | Bayesian Knowledge Tracing |
| Testing | Pytest |
| Version control | Git and GitHub |

The technologies listed reflect the current project implementation and dependencies; individual components still require runtime verification.

## Testing and Evaluation Framework

The project includes automated tests and evaluation scripts for the adaptive learning pipeline.

### Automated Tests
The existing test suite covers areas including:
- End-to-end question-answer processing.
- Correct and incorrect answer handling.
- Question repetition prevention and question-pool reset.
- Student registration and relationship management.
- Teacher dashboard APIs.
- Parent dashboard APIs.
- Voice emotion API handling and emotion fusion.
- Session persistence and access control.

An earlier reported test run completed with **23 tests passed**. This result verifies the cases covered by that test run; it does not establish emotion classification accuracy or prove that real webcam and microphone inference works end to end.

### Evaluation Scripts
The evaluation framework includes the following scripts:

| Script | Purpose |
|---|---|
| `tools/run_evaluation.py` | Runs the evaluation workflow |
| `tools/eval_facial_emotion.py` | Evaluates facial emotion classification |
| `tools/eval_voice_emotion.py` | Evaluates voice emotion classification |
| `tools/eval_bkt.py` | Evaluates BKT behaviour |
| `tools/eval_thompson.py` | Evaluates Thompson Sampling and question selection |
| `tools/eval_session_logging.py` | Checks session logging and data integrity |

The framework is intended to produce reproducible test results, classification reports, confusion matrices, simulation outputs, and session integrity checks where applicable.

### Evaluation Metrics

**Emotion classification**
- Accuracy
- Per-class precision
- Per-class recall
- Per-class F1-score
- Confusion matrix
- Number of labelled test samples per class

**Bayesian Knowledge Tracing**
- Correctness of mastery updates
- Probability-bound validation
- Mastery progression across response sequences
- Persistence of student-topic mastery

**Thompson Sampling**
- Valid question-selection rate
- Repeated-question counts
- Reward-update correctness
- Topic and difficulty selection distributions

**Session logging**
- Missing and duplicate records
- Timestamp validity
- Database and CSV consistency
- Export completeness

Classification metrics require suitable labelled test data. Simulated results and automated software tests must be reported separately from measured model performance.

## Recent Code Improvements

The recent implementation changes include:

- Changed model-path resolution to use an absolute path based on the backend configuration file.
- Improved question-engine model initialization and guarded database schema inspection.
- Prevented webcam hardware initialization during automated testing.
- Added validation for empty or corrupted voice uploads.
- Introduced unique temporary filenames for voice uploads.
- Added explicit fallback indicators to voice prediction responses.
- Added voice-processing dependencies to `requirements.txt`.
- Fixed frontend session-data accumulation and session reset behaviour.
- Removed a duplicate `roundLocked` declaration.
- Added a loading guard to reduce concurrent question requests.
- Added or updated automated tests for the question engine, relationships, dashboards, voice processing, and end-to-end learning workflow.
- Added evaluation scripts for facial emotion, voice emotion, BKT, Thompson Sampling, and session logging.

## Running the Project

Run commands from the appropriate project directory. The exact environment setup may depend on the local configuration.

### Backend

```bash
cd backend
python app.py
```

### Frontend

Open a second terminal and navigate to the frontend directory (for example, `client` if that is the folder used in your checkout).

```bash
cd client
npm install
npm run dev
```

Use the local URL displayed by Vite to open the application.

### Automated Tests

From the project root:

```bash
python -m pytest -q
```

### Evaluation Framework

From the project root:

```bash
python tools/run_evaluation.py
```

Check the script's output and project documentation for the report directory and any dataset or model configuration requirements.

## Current Limitations and Future Work

- Improve facial emotion recognition for Sad and Angry.
- Validate facial emotion classification using labelled test data.
- Improve real Wav2Vec2 inference and validate voice emotion classification.
- Verify emotion fusion and attention estimation with actual inputs.
- Evaluate BKT and Thompson Sampling using reproducible tests and appropriate data.
- Validate the complete webcam-to-adaptive-question workflow.
- Verify session logging and CSV exports against stored records.
- Conduct appropriate learner validation and assess the system's educational usefulness.

## Responsible Use

This project is a learning-support prototype. Facial expressions and voice characteristics do not definitively establish a person's emotional state. Predictions should be treated as estimates, and the system should not be used as a diagnostic tool. Any evaluation involving children should follow appropriate consent, privacy, and data-protection procedures.

## Repository

GitHub: https://github.com/aleganxdx/ASD-Adaptive-Learning-System
