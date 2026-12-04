# Experiment K Integration Test Report

- **Command**: `python -m pytest tools/test_facial_emotion_model.py tools/test_voice_emotion.py tools/test_multimodal.py tools/test_end_to_end_pipeline.py tools/test_experiment_i_fusion.py tools/test_experiment_j_engagement.py tools/test_experiment_k_bkt.py tools/test_experiment_k_bandit.py tools/test_adaptive_learning_scenarios.py tools/test_experiment_k_integration.py tools/test_bandit_policies.py tools/test_question_repetition.py -v`
- **Result**: **66 passed in 21.12s** (0 failed, 0 skipped).
- **Test Separation**:
  - **Mathematical Unit Tests**: `test_experiment_k_bkt.py` (exact BKT equations, pre-answer correctness, bounds, long sequences, student/topic independence), `test_experiment_k_bandit.py` (Beta-Bernoulli reproducibility, legacy reward saturation proof).
  - **Adaptive Scenarios & Integration**: `test_adaptive_learning_scenarios.py` (reward invariance, difficulty progression, pool exhaustion, student isolation), `test_experiment_k_integration.py` (production defaults `ENABLE_EXPERIMENTAL_ADAPTATION = False`, Flask `/api/question/submit`, invalid ID `404`), `test_bandit_policies.py`, `test_question_repetition.py`.
  - **Prior Experiment Regression**: `test_facial_emotion_model.py`, `test_voice_emotion.py`, `test_multimodal.py`, `test_end_to_end_pipeline.py`, `test_experiment_i_fusion.py` (real F2/H3), `test_experiment_j_engagement.py`.
