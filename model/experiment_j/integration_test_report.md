# Experiment J Integration Test Report

- **Command**: `python -m pytest tools/test_facial_emotion_model.py tools/test_voice_emotion.py tools/test_multimodal.py tools/test_end_to_end_pipeline.py tools/test_experiment_i_fusion.py tools/test_experiment_j_engagement.py -v`
- **Result**: **49 passed in 17.33s** (0 failed, 0 skipped).
- **Test Separation**:
  - **Unit & Counterfactual Invariant Tests** (`test_experiment_j_engagement.py`): production defaults (`ENABLE_EXPERIMENTAL_ENGAGEMENT = False`, `ENGAGEMENT_MODEL_PATH = None`, `ENGAGEMENT_MODE = "heuristic"`), 15-feature ordering/bounds, NaN/Inf/missing handling, explicit `Unknown`/`None` unavailable state, counterfactual emotion invariance (`Happy/Neutral/Sad/Angry` equal under identical task performance), stale exclusion, temporal EMA smoothing + session reset/isolation, and unchanged BKT/Thompson Sampling reward.
  - **Synthetic Behavioural Scenarios** (`tools/test_engagement_behaviour_scenarios.py`): `13/13` passed.
  - **Mocked Integration Tests**: `test_voice_emotion.py`, `test_multimodal.py`, `test_end_to_end_pipeline.py`.
  - **Real-Model Integration Tests**: `test_real_h3_voice_and_flask_experimental_session_isolation` in `test_experiment_i_fusion.py`.
  - **Labelled Engagement Dataset Evaluation**: **Blocked** (DAiSEE & EngageNet access-gated).
