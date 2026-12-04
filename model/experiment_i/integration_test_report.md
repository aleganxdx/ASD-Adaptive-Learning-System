# Experiment I Integration Test Report

- **Command**: `python -m pytest tools/test_facial_emotion_model.py tools/test_voice_emotion.py tools/test_multimodal.py tools/test_end_to_end_pipeline.py tools/test_experiment_i_fusion.py -v`
- **Result**: **42 passed in 19.67s** (0 failed, 0 skipped).
- **Test Separation**:
  - **Unit tests** (`test_experiment_i_fusion.py`): canonical emotion ordering, probability normalization, all 6 fusion strategies, zero-weight/NaN/Inf handling, missing modalities, staleness rejection, fallback rejection, bad checkpoint explicit unavailability, production defaults (`ENABLE_EXPERIMENTAL_FUSION = False`).
  - **Mocked integration tests**: `test_voice_emotion.py`, `test_multimodal.py`, `test_end_to_end_pipeline.py`.
  - **Real-model integration tests**: `test_real_h3_voice_and_flask_experimental_session_isolation` in `test_experiment_i_fusion.py` loaded F2 (`predict_emotion_canonical`) and H3 (`predict_voice_emotion_canonical`) on real CREMA-D recording `1074_DFA_ANG_XX` and verified Flask `/api/voice-emotion` with `ENABLE_EXPERIMENTAL_FUSION = True` across distinct child sessions (`CHILD_A`, `CHILD_B`) with `fallback=False`.
