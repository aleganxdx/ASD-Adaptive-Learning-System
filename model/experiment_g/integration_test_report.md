# Experiment G — Automated Integration Test Report

**Date**: 2026-11-27  
**Production Model**: `model/emotion_model.h5` (unchanged)

## Automated Test Suite Results

Command:
```bash
python -m pytest tools/test_facial_emotion_model.py tools/test_end_to_end_pipeline.py tools/test_multimodal.py -v
```
- **Result**: **32/32 passed** in `9.92s` (`24` facial emotion model tests + `2` end-to-end session pipeline tests + `6` multimodal engagement/fusion tests).
- Verified with `EMOTION_MODEL_PATH` overridden to:
  - `model/experiment_f/joint_fer_kdef_75_25/best_model.h5` (F2): **24/24 passed**
  - `model/experiment_f/joint_fer_kdef_50_50/best_model.h5` (F3): **24/24 passed**

## Verified Capabilities

- Checkpoint loading via `EMOTION_MODEL_PATH` environment variable in `backend/config.py`.
- Input shape `(48, 48, 1)` grayscale `float32` normalized to `[0, 1]` matching `preprocess_face()`.
- Exact class index order `["Angry", "Happy", "Neutral", "Sad"]`.
- Valid 4-class softmax probabilities summing to ~`1.0` and confidence calculation.
- Edge-case handling (all-black, all-white, `1×1` pixel input).
- Flask `/get_state` endpoint and `emotion_engine.predict_emotion()` compatibility.
