# IEEE Draft Support: Requirements and Test Traceability

## Completion audit

The repository contains implementations for the principal planned modules: authentication and role-linked profiles, parent and teacher dashboards, webcam emotion analysis, voice emotion analysis, emotion/attention state, adaptive question selection, Bayesian Knowledge Tracing (BKT), answer/reward handling, and session logging/export.

**Do not claim 100% verified completion yet.** Code for these features exists, but completion also requires a working clean environment, end-to-end checks on the target machine, and evidence for the model and system quality claims. In particular:

- The current `.venv-ieee` Python 3.10 environment has Flask and pytest but lacks TensorFlow. The `.venv` Python 3.12 environment does not provide a usable TensorFlow install. This prevents the full app test suite from importing the backend in the current workspace.
- Labelled facial and voice evaluation reports now exist; use their metrics below with the stated dataset limitations.
- Camera/microphone behavior, performance targets, accessibility, security/privacy controls, and deployment on a clean machine still need documented verification.
- Paper submission/communication status must be supported by the actual conference submission confirmation; it cannot be inferred from code.

An earlier backend/API and learning-flow run reported 94 passing tests using a test-only facial-engine stub; it excluded `test_voice_emotion.py`. It validates selected software flows, **not** real facial inference or measured emotion accuracy. Separate earlier voice checks passed 8 structural tests and one synthetic-audio inference smoke check; neither establishes voice accuracy.

### Final test run (2026-10-25)

- **15/15 passed**: bandit policy, multimodal fusion, and engagement-feature unit tests (`test_bandit_policies.py`, `test_multimodal.py`, `test_engagement_model.py`) using `.venv-ieee` / Python 3.10.
- **Full pytest collection blocked by the local environment**: 9 backend/evaluation modules could not import because TensorFlow is absent from `.venv-ieee`. Attempting to add the Python 3.12 `.venv` packages to Python 3.10 caused an incompatible NumPy binary import (`cp312` extension under Python 3.10); this mixed-path attempt is not a valid test result.
- **Face/voice model evaluation**: use the saved measured reports below. Face: 5,212 labeled images, 73.43% accuracy, macro-F1 0.72, zero inference errors; the test data was previously reused during model comparisons, so this is development feedback, not a clean final generalization result. Voice: 971 CREMA-D clips from 18 held-out actors, 43.56% accuracy and macro-F1 0.38, zero fallbacks/errors; acted-speech results do not establish performance on learners.
- This test run did **not** verify physical camera/microphone operation, performance targets, accessibility, privacy/retention, a clean install, or educational outcomes. The earlier 94-test run and user-reported end-to-end test remain separate evidence and must not be added to this 15-test count.

## Presentation outline

1. **Problem statement:** Fixed learning activities do not respond to the learner’s observed engagement and progress; describe this project as a learning-support prototype.
2. **Objectives:** Build role-based access and progress views; estimate facial/voice emotion and attention; select questions adaptively; track topic mastery; log sessions.
3. **Literature survey:** Compare emotion-aware learning, facial/voice affect recognition, BKT, and Thompson Sampling. Cite primary papers and explain the gap addressed. Do not claim clinical emotion detection.
4. **System design/methodology:** Browser dashboard → Flask API → camera/audio and emotion processing → fusion/attention state → Thompson question selection and BKT update → SQLite logs and dashboards. Include model inputs/outputs and the adaptation/reward flow.
5. **Implementation progress:** Show implemented modules and a truthful verification status. State “core feature implementation present; validation incomplete” until the pending tests/data below pass.
6. **Paper communication:** Add conference name, submission date, paper ID, and confirmation status only after submission. Attach the confirmation in the presentation/report appendix if required by the guide.
7. **Verification results:** Include software test counts separately from labelled-data results and simulations. Do not present smoke tests or mock outputs as accuracy.

## Section 5 — System requirements

### 5.1 Functional requirements

| ID | Requirement | Acceptance condition |
|---|---|---|
| FR-01 | The system shall register and authenticate users and maintain role-specific access. | Valid credentials establish a session; invalid credentials are rejected; protected routes require authentication. |
| FR-02 | The system shall support parent-child links and teacher-child assignments. | A valid relationship is persisted and visible to the authorized role; invalid or unauthorized linking is rejected. |
| FR-03 | The system shall capture webcam frames and return one of Angry, Happy, Neutral, or Sad with confidence. | Valid face input produces a supported label and bounded confidence; no-face/camera-unavailable cases do not crash the service. |
| FR-04 | The system shall accept microphone audio and return a voice-emotion estimate with confidence and a fallback indicator. | Valid audio is processed; missing, empty, or invalid uploads receive a controlled error; fallback output is explicitly marked. |
| FR-05 | The system shall combine available face/voice estimates and calculate attention/engagement state. | Fusion follows the documented confidence/neutral rules; absent modality is handled without invalid state. |
| FR-06 | The system shall select a suitable available question using learner state, emotion/attention context, and Thompson Sampling. | A valid question is selected when available; immediate repeats are avoided; exhausted pools are handled. |
| FR-07 | The system shall evaluate answers, update score/streak/reward, and update per-topic BKT mastery. | Correct and incorrect responses update the expected fields; mastery remains bounded and is persisted per child/topic. |
| FR-08 | The system shall present authorized learner progress to parent and teacher dashboards. | Authorized users see linked/assigned learner records; unauthorized users cannot read them. |
| FR-09 | The system shall record sessions, attempts, mastery, and emotion observations and provide supported summaries/CSV exports. | Records are associated with the correct learner/session; summary/export fields and row counts match stored data. |

### 5.2 Non-functional requirements

These are **proposed acceptance targets**. Confirm thresholds with the project guide and record the actual test machine before reporting them as achieved.

| ID | Requirement | Proposed acceptance condition |
|---|---|---|
| NFR-01 Security | Role-protected data and actions shall require authentication and authorization. | Unauthenticated requests are rejected; one parent/teacher cannot access another user’s unlinked/unassigned learner. |
| NFR-02 Reliability | Invalid inputs and unavailable sensors shall fail safely. | Malformed/empty audio, missing camera, exhausted question pools, and empty session history do not crash the app or create fabricated valid records. |
| NFR-03 Performance | Interactive API calls shall respond within a usable time on the declared reference machine. | Proposed: non-model API p95 ≤ 2 s; warm voice-chunk inference p95 ≤ 5 s. Measure cold model load separately. |
| NFR-04 Privacy | Raw audio/video shall not be retained beyond the stated processing need; stored observations shall be access-controlled. | Verify temp audio deletion, camera/mic stop behavior, database access controls, and disclose exactly which derived observations are logged. |
| NFR-05 Usability/accessibility | Learners and caregivers shall be able to use the core flow with clear sensor-permission and error feedback. | Manual checks cover permission denied/granted, readable status/error messages, keyboard navigation, and session start/stop. |
| NFR-06 Portability/reproducibility | The documented environment shall install and run from a clean checkout. | Create a fresh Python 3.10/3.11 environment, install pinned requirements plus pytest, start the app, and record versions/configuration. |
| NFR-07 Data integrity | Repeated polling or failed requests shall not silently duplicate or corrupt records. | DB/export counts and timestamps remain consistent; failed observations are represented as missing/error, not valid predictions. |
| NFR-08 Evaluation validity | Performance claims shall be based on held-out, labelled data and repeatable procedures. | Record dataset/source/licence/split/class counts; exclude fallback outputs; report per-class metrics and confusion matrix. |

## Section 6 — Verification and validation

### 6.1 Test approach

Use unit tests for BKT, reward, fusion, and validation rules; API/integration tests for authentication, relationships, questions, dashboards, and persistence; manual tests for camera/microphone and usability; and separate held-out dataset evaluation for emotion classification. Repeat stochastic/simulation tests with fixed seeds. Record OS, Python/package versions, CPU/GPU, model revision, dataset split, and date.

### 6.2 Requirement test cases

| Case ID | Requirement | Scenario and steps | Expected result | Current status/evidence |
|---|---|---|---|---|
| TC-FR01-01 | FR-01 | Register a user, log in with valid credentials, then submit invalid credentials and request a protected route while logged out. | Valid login succeeds; invalid/unauthenticated requests are rejected. | Existing coverage: `tools/test_relationship_system.py`, `tools/test_parent_dashboard.py`, `tools/test_teacher_dashboard.py`; 94-test selected run passed with the caveats above. Re-run in the target environment. |
| TC-FR02-01 | FR-02 | Link a parent to a child and assign a teacher; attempt invalid/unauthorized linking. | Valid links persist; invalid/unauthorized action is rejected. | Existing coverage in `tools/test_relationship_system.py`; selected run passed. |
| TC-FR03-01 | FR-03 | Load the candidate model and evaluate labeled images from four emotion classes. | Four-class output and classification metrics computed without inference errors. | Latest user-reported run: **5,212 images, 0 inference errors, accuracy 73.43%, macro-F1 0.72** using `model/emotion_model_candidate.h5`. The same test set has informed repeated model iterations; treat this as development feedback, not an untouched final result. Dataset source/license still needs documenting. |
| TC-FR04-01 | FR-04 | Submit valid WAV, then missing, empty, and malformed audio to `/api/voice-emotion`; inspect fallback flag. | Valid audio returns supported label/confidence; invalid uploads return controlled 4xx; fallback is explicit. | Voice structural checks previously 8/8; synthetic audio smoke returned a model result. Full API route test must be run in the user's complete environment. |
| TC-FR05-01 | FR-05 | Exercise equal, neutral, and disagreeing face/voice predictions; test one modality absent and attention boundary inputs. | Fusion follows implementation rules and state remains valid. | Partial existing coverage in `tools/test_voice_emotion.py` and `tools/eval_session_logging.py`; run full voice/API cases. |
| TC-FR06-01 | FR-06 | Request questions repeatedly until pool exhaustion using varied emotion/attention; inspect topic/difficulty and duplicates. | Valid eligible questions; no immediate repeat; exhaustion/reset handled. | Existing coverage in `tools/test_question_repetition.py` and `tools/eval_thompson.py`; selected run passed. |
| TC-FR07-01 | FR-07 | Submit correct and incorrect answers over a topic sequence; inspect points, streak, reward, attempts, and mastery. | Correct state transitions and bounded/persisted BKT mastery. | Existing coverage in `tools/test_end_to_end_pipeline.py`, `tools/eval_bkt.py`, and `tools/eval_thompson.py`; selected run passed. |
| TC-FR08-01 | FR-08 | Query parent/teacher dashboards as authorized and unauthorized users. | Authorized linked/assigned data is returned; other learners are inaccessible. | Existing dashboard tests; selected run passed. |
| TC-FR09-01 | FR-09 | Start/stop a session, answer questions, query summaries, and export CSV; compare export with DB rows. | Correct learner/session association, timestamps, totals, and export contents; polling creates no duplicates. | Existing coverage in `tools/eval_session_logging.py`; selected run passed. |
| TC-NFR01-01 | NFR-01 | Try protected routes without login and access another user's learner ID. | Requests are denied without leaking records. | Some unauthorized dashboard checks exist; complete role matrix/security review not yet documented. |
| TC-NFR02-01 | NFR-02 | Deny webcam/microphone access; upload malformed media; exhaust question pool. | App remains responsive and returns explicit fallback/error states. | Partial invalid-audio/session tests exist; browser/sensor test remains manual. |
| TC-NFR03-01 | NFR-03 | Warm up model; measure ≥100 non-model API calls and ≥100 valid voice chunks; report p50/p95/max separately. | Compare measurements with approved targets; report hardware and cold-start time. | Not run. |
| TC-NFR04-01 | NFR-04 | Inspect temporary files and stored records after voice request/session stop; attempt cross-role record access. | Temporary raw audio is removed; only documented derived fields persist; access is denied appropriately. | Temp-file cleanup is implemented; end-to-end retention/access verification not run. |
| TC-NFR05-01 | NFR-05 | Manually complete learner/caregiver flows with mic/camera allowed and denied; keyboard-navigate key screens. | Clear feedback and completion without hidden sensor failure; log accessibility issues. | Not run. |
| TC-NFR06-01 | NFR-06 | On a clean Python 3.10/3.11 environment, install requirements + pytest, import model/app, run tests. | Reproducible successful install and documented test result. | Not complete; current Python 3.12 `.venv` lacks core dependencies and TensorFlow 2.14 is pinned. |
| TC-NFR07-01 | NFR-07 | Compare DB and CSV row counts/IDs/timestamps after repeated polling and a failed observation. | No duplicate or silently fabricated valid row; export matches stored data. | Existing session logging tests passed in the selected run; repeat from clean DB before paper submission. |
| TC-NFR08-01 | NFR-08 | Run evaluators against labeled face and voice data; verify class counts and exclude fallback outputs. | Confusion matrix and per-class precision/recall/F1/accuracy computed only from labeled predictions. | Facial metrics measured on 5,212 labeled images (source/split provenance still needs documenting). Voice metrics measured on 971 CREMA-D clips from 18 held-out speakers; 0 fallbacks and 0 inference errors. Report file contains the numerical confusion matrix; PNG generation is unavailable in this environment because matplotlib is not installed. |

### 6.3 Results currently available

- **94 selected backend/API, BKT, Thompson Sampling, and session tests passed** in the local Python 3.10 test environment. The run injected a deterministic facial-engine stub and excluded the voice endpoint test module; it is not a complete sensor/model test.
- **End-to-end learning cycle:** user-reported `tools/test_end_to_end_pipeline.py::TestEndToEndPipeline::test_complete_question_answer_cycle` passed (**1 passed in 8.43 s**), covering session start, question selection, answer/reward/BKT updates, repeat avoidance, mastery lookup, and session persistence.
- **Facial model, earlier baseline:** user-reported `model/emotion_model.h5` evaluation on **5,212 labeled images**: accuracy **61.80%**, macro-F1 **0.59**, and zero inference failures.
- **Facial model, latest candidate:** user-reported evaluation of `model/emotion_model_candidate.h5` on the same **5,212 labeled images**: accuracy **73.43%**, macro precision/recall/F1 **0.72/0.72/0.72**, weighted precision/recall/F1 **0.74/0.73/0.74**, and zero inference failures. Per-class precision/recall/F1: Angry 0.69/0.69/0.69; Happy 0.91/0.87/0.89; Neutral 0.65/0.65/0.65; Sad 0.62/0.66/0.64. This candidate was promoted byte-for-byte to `model/emotion_model.h5`; the previous production model is backed up as `model/emotion_model_pre_73_backup.h5`. The test set was used in multiple model comparisons; report this as development feedback. Dataset source/license must be documented and a new untouched test set is needed for a final generalization result.
- An earlier voice structural run passed **8/8** checks. A single synthetic WAV smoke check produced `neutral`, confidence `0.66`, `fallback: false`; this is pipeline evidence only, not accuracy evidence.
- **Voice model:** evaluated the real `superb/wav2vec2-base-superb-er` model on **971 CREMA-D clips** from **18 held-out actors**: accuracy **43.56%**, macro precision **0.50**, macro recall **0.43**, macro-F1 **0.38**; weighted precision **0.50**, weighted recall **0.44**, weighted-F1 **0.39**; 0 fallbacks and 0 inference errors. Per-class precision/recall/F1: Angry 0.36/0.94/0.52; Happy 0.31/0.10/0.16; Neutral 0.55/0.15/0.24; Sad 0.79/0.50/0.62. This is acted-speech cross-dataset evaluation and must not be presented as learner-speech or educational-outcome evidence. The weak Happy and Neutral recall should be reported.
- Performance, accessibility, full privacy/retention, and clean-install criteria have not been measured.

### 6.4 Commands to run in the complete local environment

Use Python 3.10 or 3.11 to match the pinned TensorFlow 2.14 stack:

```powershell
py -3.10 -m venv .venv-ieee
.venv-ieee\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -v
python tools/run_evaluation.py
```

Before the final accuracy run, place the labelled, held-out test sets in the folder structures below and verify the dataset licence/source and official split:

```text
eval_data/facial/{angry,happy,neutral,sad}/   # JPG/JPEG/PNG/BMP/TIFF
eval_data/voice/{angry,happy,neutral,sad}/    # WAV; 16 kHz mono recommended
```

### 6.5 Future-work status and evidence boundary

| Future-work item | Status in current implementation | Evidence still needed |
|---|---|---|
| Combine facial expression, voice, gaze, task performance, and behavioral interactions | Partial implementation: confidence-weighted face/voice emotion fusion, optional MediaPipe iris-based coarse gaze proxy, recent answer accuracy, response pacing, and interaction events feed a weighted engagement heuristic. Voice model was measured on CREMA-D, but performance is weak for Happy and Neutral. | Validate the gaze proxy and multimodal fusion with consented synchronized observations; report the voice limitations and missing modalities. |
| Replace fixed attention mapping with learned engagement estimation | Training/evaluation and runtime-loading workflow implemented. No trained artifact exists; runtime continues to use the heuristic. | Approved human-labeled observations, at least five participants with both classes represented in each grouped fold, then inspect the participant-separated metrics report and limitations. |
| Compare Thompson Sampling, Epsilon-Greedy, and UCB | Implemented for offline selection and synthetic comparison. | Run `python tools/test_bandit_policies.py` and `python tools/eval_bandit_policies.py`; report the generated CSV explicitly as synthetic simulation, not learner evidence. |
| Controlled user study and educational outcomes | Protocol draft prepared; no approval or study has occurred. | Guide/institution ethics approval, approved protocol/materials, participant/guardian permission and learner assent as applicable, recruitment, and measured outcomes. This work cannot be represented as completed until those steps and the study are actually carried out. |

The label schema/guide and an unapproved study protocol draft are prepared. No ethics approval, learner-study result, gaze validation, or learned engagement-model result is available. Do not describe those items as empirically completed in the IEEE paper until corresponding approval and evidence exist.

For the IEEE paper, report the 94 software tests separately from the model metrics. Include accuracy, per-class precision/recall/F1, confusion matrix, and sample count only after the labelled-data evaluators complete successfully.
