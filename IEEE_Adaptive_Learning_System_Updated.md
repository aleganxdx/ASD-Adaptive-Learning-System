# A Multimodal Emotion-Aware Adaptive Learning Prototype for Autism-Supportive Education

Tanish Dogra (1NT23IS231) | Naresh Kumar (1NT23IS140)  
Arun Kumar (1NT23IS032) | Souvik (1NT23IS214)  
Department of Information Science and Engineering, Nitte Meenakshi Institute of Technology, Bengaluru, India  
Project Guide: Mrs. Akarsha D. P., Assistant Professor

## Abstract

This paper presents a web-based adaptive-learning prototype that combines facial and speech-emotion estimates with learner response signals to support content selection and progress tracking. The Flask application includes webcam facial inference using a four-class residual convolutional neural network (CNN), speech-emotion inference using the pretrained `superb/wav2vec2-base-superb-er` model, confidence-aware face/voice fusion, an explicitly heuristic engagement score, Thompson-sampling question selection, Bayesian Knowledge Tracing (BKT), role-oriented learner dashboards, and session records. The facial model achieved 73.43% accuracy and 0.72 macro-F1 on 5,212 labeled images. Speech-emotion inference achieved 43.56% accuracy and 0.38 macro-F1 on 971 actor-held-out CREMA-D clips, with no inference errors or fallbacks; performance was particularly weak for Happy and Neutral. A synthetic stationary-bandit experiment (100 runs of 500 decisions) produced mean reward per decision of 0.6959 for Thompson Sampling, 0.6723 for Epsilon-Greedy, and 0.6535 for UCB. Fifteen policy, multimodal-fusion, and engagement-feature unit tests passed in the current workspace. The facial evaluation set was reused during model comparisons, the full backend suite could not be collected in the current dependency environment, and no learner study or educational-outcome evaluation has been conducted. The results therefore describe a software prototype and offline tests, not clinical or pedagogical effectiveness.

## Index Terms

Autism-supportive education, adaptive learning, facial expression recognition, speech emotion recognition, multimodal fusion, Thompson Sampling, Bayesian Knowledge Tracing, Flask.

--- TWO COLUMNS ---

## I. INTRODUCTION

Digital learning platforms commonly adapt material using answer correctness, response history, or estimated mastery. These signals describe task performance but may not reflect a learner’s immediate experience. An adaptive interface can therefore benefit from considering additional observations while avoiding the assumption that an inferred emotion is a direct measurement of attention, engagement, or wellbeing. This distinction is especially important in systems intended to support autistic learners: the system should be presented as an educational prototype, not as a diagnostic or therapeutic tool.

This work documents an implemented web application that brings together facial and speech-emotion inference, question adaptation, topic-level mastery tracking, and parent/teacher progress views. The application is designed for autism-supportive learning activities, but it has not been evaluated with autistic children or other learner participants. The paper reports the current implementation and available offline evidence, and separates measured classification results from simulations and unverified user-facing behavior.

The contributions are: 1) integration of facial and speech-emotion estimators with confidence-aware fusion; 2) a question-answer flow using Thompson Sampling, reward updates, and BKT mastery estimates; 3) an offline comparison of Thompson Sampling, Epsilon-Greedy, and UCB; and 4) a reproducible account of current evaluation results and their limits.

## II. RELATED WORK

Convolutional neural networks are widely used to learn facial-expression representations from labeled images. FER2013 helped establish a public benchmark for facial-expression classification [1]. Residual connections support deeper networks by allowing identity shortcuts [2]. In this implementation, the facial classifier is a custom residual CNN trained on 48 × 48 grayscale images; the paper does not attribute the model to Squeeze-and-Excitation, which is not part of the current training architecture.

Speech emotion recognition can use representations learned from raw audio. Wav2vec 2.0 introduced self-supervised speech representation learning with a convolutional feature encoder and Transformer context network [3]. SUPERB provides a benchmark framework for comparing pretrained speech representations across tasks [4]. CREMA-D is a multimodal acted-emotion corpus containing actor-produced audio and video clips [5]. Its acted expressions are useful for benchmarking but do not represent spontaneous learner speech.

Bayesian Knowledge Tracing models the probability that a learner has mastered a skill from a sequence of correct and incorrect responses [6]. Contextual bandit methods select actions using context and reward feedback; Thompson Sampling, Epsilon-Greedy, and Upper Confidence Bound (UCB) are common exploration strategies [7]–[10]. In this system, facial/voice affect estimates and task signals are used as contextual inputs, while answer outcomes and related response signals contribute to the question-selection reward. These methods are implemented as software mechanisms; their effect on real learning outcomes remains untested.

## III. PROBLEM STATEMENT AND OBJECTIVES

The problem addressed is the absence of a single learning-support prototype that connects affect-related observations, learner responses, adaptive question selection, mastery estimates, and caregiver/teacher progress views. The project objectives are to: (1) estimate four facial and speech emotion categories; (2) combine available modalities while handling confidence and missing signals; (3) provide adaptive questions and update topic mastery; (4) record learning sessions and expose authorized progress dashboards; and (5) evaluate the software modules and emotion classifiers on available labeled data without overstating learner-level validity.

## IV. SYSTEM ARCHITECTURE

The system is a Flask web application with browser dashboards and a SQLite database accessed through Flask-SQLAlchemy. The perception path uses OpenCV face detection and a Keras residual CNN for facial classification. Audio supplied to the voice endpoint is processed by a pretrained Wav2Vec2 emotion-classification pipeline; failures are represented with a fallback flag. The application combines available face and voice outputs using confidence-weighted categorical fusion. An engagement score can incorporate available facial, voice, gaze-proxy, task-accuracy, response-time, and interaction features. This score is a fixed weighted heuristic unless a trained engagement model is present; no trained learner-engagement artifact is currently available.

The learning path selects an available question using the configured Thompson Sampling policy and contextual weights. The answer endpoint checks correctness, calculates a reward, stores an attempt, and updates the learner’s topic-level BKT probability. Session summaries and progress are made available to authenticated parent/teacher views according to stored links and assignments. The webcam path and audio endpoint are implemented, but synchronized multimodal measurements have not been validated in a live learner study.

**Fig. 1.** System flow: browser and sensors → Flask APIs → facial/audio inference → confidence-aware fusion and heuristic engagement score → Thompson-sampling question selection → answer reward and BKT update → SQLite records and authorized progress dashboards.

## V. METHODOLOGY AND IMPLEMENTATION

### A. Facial Emotion Inference

The model accepts a 48 × 48 grayscale face crop and produces a softmax distribution over Angry, Happy, Neutral, and Sad. The training implementation uses residual convolutional blocks, batch normalization, spatial dropout, global average pooling, a dense layer, and a four-class output. Online inference uses Haar-cascade face detection [11], a minimum confidence threshold of 0.25, frame skipping, and majority-vote smoothing over a three-prediction window. The reported classifier metrics come from per-image inference on the labeled folder dataset; they do not measure webcam performance or recognition of autistic learners.

### B. Speech Emotion and Fusion

The audio engine uses `superb/wav2vec2-base-superb-er`, maps its emotion labels to the project’s four-class schema, and resamples audio to 16 kHz when needed. It returns the predicted class, confidence, and a fallback indicator. The evaluator excluded no samples due to fallback or inference failure in the reported CREMA-D subset. Fusion weights available face and voice predictions by their confidence. Missing or zero-confidence predictions are omitted rather than treated as ground truth.

### C. Engagement and Question Adaptation

The engagement score renormalizes fixed feature weights over the signals currently available: face 0.30, voice 0.20, gaze 0.25, task performance 0.15, response behavior 0.05, and interaction 0.05. The current score is an operational heuristic and has no participant-labeled validation. A learned-model loading/training path exists, but no trained artifact is used by the current runtime.

For question selection, the application uses Thompson Sampling by default and supports Epsilon-Greedy and UCB alternatives. Contextual weights reflect the current learner state. The reward uses correctness and available attention/emotion/response information. Correctness also updates per-topic BKT mastery with the learner model’s transition, slip, and guess parameters. A reproducible synthetic comparison evaluates the three policies on a stationary Bernoulli task with known arm probabilities; it is not a user experiment.

### D. Application and Data Layer

The application implements registration/login, learner profiles, parent-child links, teacher assignments, learner/parent/teacher views, question attempts, topic mastery, session summaries, and database-backed records. The API also exposes facial state and voice-emotion processing. The product is a prototype, and the current evaluation does not constitute a security audit, accessibility assessment, or deployment validation.

## VI. EXPERIMENTAL SETUP

### A. Facial Classifier

The production facial model was evaluated on 5,212 labeled images across four classes (Angry 958, Happy 1,774, Neutral 1,233, Sad 1,247). Inference used the production preprocessing and prediction functions, with zero failed images. The project records a four-class local image set; its dataset source, licensing, and split provenance must be confirmed before publication. The same labeled test set was used in multiple model comparisons, so the resulting score is development feedback and may be optimistic.

### B. Speech Classifier

The speech classifier was evaluated on 971 CREMA-D audio clips from 18 held-out actors, restricted to Angry (252), Happy (252), Neutral (215), and Sad (252). Model outputs were evaluated against the dataset labels. All 971 clips produced non-fallback predictions and no inference errors. This is actor-held-out, cross-dataset evidence for acted speech; it is not a measurement on children, spontaneous speech, or an educational session.

### C. Software Tests and Simulations

The current test run executed 15 unit tests covering policy behavior, confidence-aware multimodal fusion, missing-modality handling, and engagement feature schemas; all passed. A separate earlier selected backend run reported 94 passed tests using a test-only facial-engine stub and excluding the voice-endpoint test. The end-to-end question-answer cycle was separately reported as passing. In the current workspace, full pytest collection is blocked because the Python 3.10 test environment lacks TensorFlow; importing Python 3.12 NumPy binaries into that environment is incompatible. These separate results must not be added together as one complete passing suite.

The bandit comparison used 500 decisions per run, 100 repetitions, seed 20261025, and Bernoulli reward means 0.72, 0.54, and 0.36. The BKT CSV is also generated by a fixed-seed synthetic simulation. Neither simulation includes learner data.

### D. Functional Requirement Traceability

| ID | Functional requirement and test scenario | Evidence/status |
|---|---|---|
| FR-01 | Register/login; reject invalid credentials; protect authenticated routes. | Covered in an earlier selected backend suite (94 tests); not rerun in the current environment. |
| FR-02 | Create parent-child links and teacher assignments; reject unauthorized access. | Covered in earlier selected relationship/dashboard tests; current full-suite collection is blocked. |
| FR-03 | Return a supported four-class label for a face; handle no-face or unavailable camera. | Classifier measured on 5,212 labeled images; physical webcam/manual failure-path check remains unverified. |
| FR-04 | Process valid audio and safely identify invalid/unavailable audio, with fallback marked. | CREMA-D evaluation completed on 971 clips with no fallbacks; microphone and live upload test is not part of the measured dataset result. |
| FR-05 | Fuse available face/voice signals and omit missing or zero-confidence modalities. | Multimodal unit tests passed in current 15-test subset. |
| FR-06 | Select an available non-repeating question according to policy and learner context. | Policy unit tests passed; separate end-to-end cycle previously reported passed. |
| FR-07 | Grade answers, calculate reward, and update per-topic BKT mastery. | Earlier end-to-end cycle and selected backend tests reported passed; not rerun in current environment. |
| FR-08 | Store sessions/attempts and show progress only to linked or assigned adult accounts. | Earlier selected session/dashboard tests reported passed; current full-suite collection is blocked. |

### E. Non-Functional Requirement Traceability

| ID | Requirement and test scenario | Evidence/status |
|---|---|---|
| NFR-01 Security | Exercise login protection and cross-user/role access denials. | Selected backend tests previously passed; no current security audit. |
| NFR-02 Reliability | Submit malformed/empty audio, remove a modality, and exhaust question choices. | Fusion missing-modality tests passed; remaining sensor and route failure checks are not fully rerun. |
| NFR-03 Performance | Measure warm API and audio-inference latency on a named device. | Not measured; do not retain the old paper’s unverified FPS/latency claims. |
| NFR-04 Privacy | Check audio/video retention, temporary-file cleanup, and access controls. | Not fully audited. |
| NFR-05 Usability/accessibility | Manually check permissions, error messages, keyboard access, and start/stop flow. | Not measured. |
| NFR-06 Portability | Install and run from a clean supported Python environment. | Not verified; current workspace dependency mismatch prevents full suite collection. |
| NFR-07 Data integrity | Compare database records and exports after polling and failed requests. | Earlier selected session tests reported passed; clean-database repetition remains. |
| NFR-08 Evaluation validity | Check label counts, per-class metrics, confusion matrices, and fallback exclusions. | Face and voice reports provide these metrics; face test reuse and dataset provenance limit generalization claims. |

## VIII. RESULTS

### A. Facial Emotion Classification

The facial classifier achieved 73.43% accuracy, macro precision 0.72, macro recall 0.72, and macro-F1 0.72. Weighted precision, recall, and F1 were 0.74, 0.73, and 0.74, respectively. Table I shows class-level metrics. Happy had the strongest F1 (0.89); Sad had the lowest (0.64).

**Table I. Facial emotion classification metrics**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Angry | 0.69 | 0.69 | 0.69 | 958 |
| Happy | 0.91 | 0.87 | 0.89 | 1,774 |
| Neutral | 0.65 | 0.65 | 0.65 | 1,233 |
| Sad | 0.62 | 0.66 | 0.64 | 1,247 |
| Macro average | 0.72 | 0.72 | 0.72 | 5,212 |
| Weighted average | 0.74 | 0.73 | 0.74 | 5,212 |

**Table II. Facial confusion matrix (rows: true class; columns: predicted class)**

| True \ Predicted | Angry | Happy | Neutral | Sad |
|---|---:|---:|---:|---:|
| Angry | 660 | 31 | 104 | 163 |
| Happy | 55 | 1,542 | 108 | 69 |
| Neutral | 79 | 77 | 806 | 271 |
| Sad | 165 | 44 | 219 | 819 |

### B. Speech Emotion Classification

The voice model achieved 43.56% accuracy, macro precision 0.50, macro recall 0.43, and macro-F1 0.38. Weighted precision, recall, and F1 were 0.50, 0.44, and 0.39. Angry recall was high (0.94), while Happy and Neutral recall were low (0.10 and 0.15). These class differences limit the usefulness of voice emotion as a standalone signal in this configuration.

**Table III. Voice emotion classification metrics on actor-held-out CREMA-D**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Angry | 0.36 | 0.94 | 0.52 | 252 |
| Happy | 0.31 | 0.10 | 0.16 | 252 |
| Neutral | 0.55 | 0.15 | 0.24 | 215 |
| Sad | 0.79 | 0.50 | 0.62 | 252 |
| Macro average | 0.50 | 0.43 | 0.38 | 971 |
| Weighted average | 0.50 | 0.44 | 0.39 | 971 |

**Table IV. Voice confusion matrix (rows: true class; columns: predicted class)**

| True \ Predicted | Angry | Happy | Neutral | Sad |
|---|---:|---:|---:|---:|
| Angry | 237 | 8 | 4 | 3 |
| Happy | 204 | 26 | 10 | 12 |
| Neutral | 143 | 20 | 33 | 19 |
| Sad | 83 | 29 | 13 | 127 |

### C. Policy Simulation and Software Tests

In the synthetic bandit comparison, Thompson Sampling obtained mean reward 0.6959 per decision, mean cumulative regret 12.00 per run, and optimal-arm selection rate 0.890. Epsilon-Greedy obtained 0.6723, 23.35, and 0.798; UCB obtained 0.6535, 31.94, and 0.729. These values depend on the selected stationary reward means and random seed and should be described only as simulation results.

**Table V. Synthetic policy comparison (500 decisions × 100 repetitions)**

| Policy | Mean reward/decision | Mean regret/run | Optimal-arm rate |
|---|---:|---:|---:|
| Thompson Sampling | 0.6959 | 12.00 | 0.890 |
| Epsilon-Greedy | 0.6723 | 23.35 | 0.798 |
| UCB | 0.6535 | 31.94 | 0.729 |

The current executable unit-test subset passed 15/15 tests. The earlier 94-test run and end-to-end test provide additional, separately qualified software evidence. Full backend verification was not completed in the current local environment.

## IX. DISCUSSION AND LIMITATIONS

The results show that the application’s main software components are integrated and that the face classifier performs better than the evaluated voice classifier on their respective labeled datasets. The metrics are not directly comparable because the modalities use different datasets, class sampling, and recording conditions. The voice model’s weak Happy and Neutral recall argues against treating its output as a reliable learner-state measurement without further model and domain evaluation. Confidence-aware fusion can exclude unavailable or fallback signals, but fusion logic tests do not demonstrate improved emotion recognition or engagement validity.

Several limitations remain. First, the facial test set was reused during model development and its source/split/licence provenance is not fully recorded; an untouched external test set is needed. Second, CREMA-D contains acted expressions from adult actors, and the measured result cannot establish performance on learner speech. Third, the engagement score is a fixed heuristic and there is no validated learner-engagement model. Fourth, no synchronized multimodal user study, clinical evaluation, accessibility study, privacy audit, performance benchmark, or clean-environment installation test was completed. Fifth, full backend test collection was blocked by missing/incompatible dependencies in the current workspace. Lastly, the simulations use synthetic rewards and cannot support claims about learner preference or educational improvement.

## X. CONCLUSION AND FUTURE WORK

This paper describes a web-based adaptive-learning prototype integrating facial and speech-emotion estimation, confidence-aware fusion, heuristic engagement scoring, Thompson-sampling question selection, BKT mastery tracking, and role-oriented progress views. The facial model obtained 73.43% accuracy on 5,212 labeled images; the voice model obtained 43.56% accuracy on 971 actor-held-out CREMA-D clips. Software tests and policy simulations indicate that selected modules execute as designed, but do not establish learner benefit. The voice classification weakness, reused facial test set, environment-blocked backend suite, and absence of learner evaluation limit the strength of conclusions.

Future work should evaluate the facial model on an untouched, fully documented split; improve and validate speech emotion on appropriate, ethically collected speech; train an engagement model on participant-separated consented labels; test synchronized modalities with an approved protocol; measure latency, usability, privacy, and accessibility; and compare policies using real learner outcomes only after required ethical review and consent. Until such work is completed, the system should be described as a research prototype and not as a validated intervention for ASD.

## ACKNOWLEDGMENT

The authors thank the Department of Information Science and Engineering, Nitte Meenakshi Institute of Technology, Bengaluru, and project guide Mrs. Akarsha D. P. for academic guidance and support.

## REFERENCES

[1] I. J. Goodfellow et al., “Challenges in representation learning: A report on three machine learning contests,” in *Proc. ICONIP Workshop*, 2013.

[2] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition*, 2016, pp. 770–778.

[3] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, “wav2vec 2.0: A framework for self-supervised learning of speech representations,” in *Advances in Neural Information Processing Systems*, vol. 33, 2020, pp. 12449–12460.

[4] S.-W. Yang et al., “SUPERB: Speech processing Universal PERformance Benchmark,” in *Proc. Interspeech*, 2021, pp. 1194–1198.

[5] H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, and R. Verma, “CREMA-D: Crowd-sourced emotional multimodal actors dataset,” *IEEE Trans. Affective Computing*, vol. 5, no. 4, pp. 377–390, 2014, doi: 10.1109/TAFFC.2014.2336244.

[6] A. T. Corbett and J. R. Anderson, “Knowledge tracing: Modeling the acquisition of procedural knowledge,” *User Modeling and User-Adapted Interaction*, vol. 4, no. 4, pp. 253–278, 1994.

[7] W. R. Thompson, “On the likelihood that one unknown probability exceeds another,” *Biometrika*, vol. 25, no. 3/4, pp. 285–294, 1933.

[8] O. Chapelle and L. Li, “An empirical evaluation of Thompson sampling,” in *Advances in Neural Information Processing Systems*, vol. 24, 2011.

[9] L. Li, W. Chu, J. Langford, and R. E. Schapire, “A contextual-bandit approach to personalized news article recommendation,” in *Proc. Int. Conf. World Wide Web*, 2010, pp. 661–670.

[10] P. Auer, N. Cesa-Bianchi, and P. Fischer, “Finite-time analysis of the multiarmed bandit problem,” *Machine Learning*, vol. 47, pp. 235–256, 2002.

[11] P. Viola and M. Jones, “Rapid object detection using a boosted cascade of simple features,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition*, 2001, pp. I-511–I-518.

[12] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. Cambridge, MA, USA: MIT Press, 2018.
