# Experiment I: Initial Repository, Checkpoint & Multimodal Audit (Phase I0)

## 1. Existing Pipeline & Fusion Audit

1. **Facial predictions (`backend/emotion_engine.py`, `backend/camera.py`)**:
   - `backend/emotion_engine.py` loads `MODEL_PATH` (`os.environ.get("EMOTION_MODEL_PATH", "model/emotion_model.h5")`) once at module import, runs `preprocess_face()` -> `predict_fast()` (applying `TEMPERATURE = 1.0`), and `predict_emotion(color_roi)` returns `(EMOTIONS[best_idx], round(best_conf * 100, 1))` if `best_conf >= MIN_CONFIDENCE` (`0.25`) else `(None, 0.0)`.
   - `backend/camera.py` runs face detection (`FRAME_SKIP = 2`) and pushes predictions into `emotion_buffer` (`SMOOTH_WINDOW = 3` majority vote). When no face is detected (`face_found = False`), previous cached `emotion_buffer` / `last_conf` remain in `state`.
2. **Vocal predictions (`backend/voice_engine.py`, `backend/app.py`)**:
   - `backend/voice_engine.py` lazy-loads `superb/wav2vec2-base-superb-er` via `transformers.pipeline("audio-classification", device=0 if torch.cuda.is_available() else -1)` when `ENABLE_REAL_WAV2VEC2 = True`. No `VOICE_MODEL_PATH` or `VOICE_DEVICE` override currently exists.
   - `predict_voice_emotion()` returns `{"emotion": str, "confidence": float (0..1), "fallback": bool}`.
3. **Full four-class probability exposure**:
   - **No.** Neither `predict_emotion()` nor `predict_voice_emotion()` exposes full 4-class probability vectors (`predict_fast()` computes them internally in `emotion_engine.py` but `predict_emotion()` discards them).
4. **Current fusion implementation (`backend/multimodal.py:14-27`)**:
   - `fuse_emotion(face_emotion, face_confidence, voice_emotion, voice_confidence)` operates **only on predicted categorical labels and scalar confidences** (clamped to `[0, 1]`), summing weights per label and returning `max(scores, key=scores.get)`. It does **not** use full 4-class probability vectors, and if `scores` is empty it **silently returns `"Neutral"`**.
5. **Modality confidence calculation**:
   - Facial: `max(probs) * 100.0` (if `>= MIN_CONFIDENCE`), stored as `0..100` in `state["confidence"]` and divided by `100.0` before calling `fuse_emotion()` / `engagement_score()`.
   - Vocal: pipeline top-1 score (`0..1` float in `voice_engine.py`, or `0.0` when `is_fallback` is True in `/api/voice-emotion`).
6. **Missing, silent, invalid, or stale inputs**:
   - Empty audio (`<44` bytes) returns HTTP `400` in `/api/voice-emotion`; empty decoded samples (`len(data) == 0`) trigger `_predict_mock(..., fallback=True)`, which `app.py` zeroes (`voice_confidence = 0.0`).
   - Stale vocal predictions (`time.time() - voice_observed_at > 30` in `camera.py:269-270`) zero `voice_confidence`.
   - When both modalities have zero/invalid confidence, `fuse_emotion()` silently returns `"Neutral"`.
7. **Update frequency**:
   - Facial: every `FRAME_SKIP = 2` frames in `camera.py` (`process_thread`).
   - Vocal: event-driven on `POST /api/voice-emotion` requests.
8. **Downstream influence on engagement and question selection**:
   - `engagement_score()` (`backend/multimodal.py:30-77`) combines `face_emotion`, `face_confidence`, `voice_emotion`, `voice_confidence`, `gaze_score`, `gaze_confidence`, `task_accuracy`, `response_time_score`, and `interaction_score`.
   - Content/difficulty selection in `camera.py:301-332` branches on `smoothed` (facial emotion) and `attention`, not `fused_emotion`.
9. **Session isolation**:
   - **Not isolated.** `backend/camera.py:57` stores a single module-level global `state` dictionary shared across Flask requests (`start_camera`, `stop_camera`, `get_state`, `/api/voice-emotion`, `/submit_answer`). Concurrent student sessions would overwrite each other's `state`.
10. **Fallback distinguishability**:
    - `predict_voice_emotion()` returns `"fallback": True/False` and `/api/voice-emotion` returns `"fallback": is_fallback`, but `state["voice_emotion"]` and `state["fused_emotion"]` in `camera.py` do not carry explicit `is_fallback` / `available` flags (only `confidence == 0.0`).

---

## 2. Experiment H Verification & Missing H3 Per-Class Metrics

### 2.1 Missing H3 (`h3_wav2vec2_joint_crema_ravdess`) Per-Class Results
From `model/experiment_h/h3_wav2vec2_joint_crema_ravdess/metrics_development_eval.json` and `metrics_external_eval.json`:

**CREMA-D (`development_eval`: 970 clips, 18 speakers, Acc = 79.59%, Macro-F1 = 0.7923)**
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Angry | 0.7275 | 0.9643 | 0.8294 | 252 |
| Happy | 0.9444 | 0.6071 | 0.7391 | 252 |
| Neutral | 0.7132 | 0.8791 | 0.7875 | 215 |
| Sad | 0.8947 | 0.7450 | 0.8130 | 251 |

**RAVDESS (`external_eval`: 168 clips, 6 speakers, Acc = 79.76%, Macro-F1 = 0.7831)**
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Angry | 0.9375 | 0.9375 | 0.9375 | 48 |
| Happy | 0.7414 | 0.8958 | 0.8113 | 48 |
| Neutral | 0.6552 | 0.7917 | 0.7170 | 24 |
| Sad | 0.8182 | 0.5625 | 0.6667 | 48 |

### 2.2 H3 Selection Criterion Verification
- In Experiment H, `h1_wav2vec2_crema_frozen` achieved `0.8001` val Macro-F1 (CREMA-D val) and `h2_wav2vec2_crema_partial_ft` achieved `0.7798` val Macro-F1 (CREMA-D val), while `h3_wav2vec2_joint_crema_ravdess` achieved `0.7781` val Macro-F1 (joint CREMA-D + RAVDESS val).
- Thus H3 was **not** the highest on CREMA-D-only validation; it was selected based on **cross-corpus generalization** (H1 and H2 collapsed to `42.26%` accuracy / `0.2956` and `0.3617` Macro-F1 on RAVDESS `external_eval`, whereas H3 achieved `79.59%` on CREMA-D and `79.76%` on RAVDESS, `79.68%` domain-balanced).

### 2.3 CREMA-D 971 vs 970 Clips Discrepancy
- Historical `eval_reports/voice_emotion_predictions.csv` had `971` clips across actors `1074`–`1091` (`252` Angry, `252` Happy, `215` Neutral, `252` Sad).
- During Experiment H (`tools/prepare_voice_datasets.py`), `1` Sad clip in actors `1074`–`1091` was excluded by the audio integrity check (`silent_or_short` / `unreadable_audio`), leaving `970` valid clips (`251` Sad).

### 2.4 Compatibility Test Verification
- `tools/test_voice_emotion.py` only exercised `_predict_mock` (`dummy_path.wav` and a 44-byte empty WAV header) and a local `fuse_helper()`. **Existing compatibility tests did not load H3 or run real neural voice inference.**

---

## 3. Candidate Checkpoints (Phase I1)
- **Facial F2 (`joint_fer_kdef_75_25`)**: `model/experiment_f/joint_fer_kdef_75_25/best_model.h5`
  - SHA-256: `5f332d5a9233af6b926a71a8a1e68d72acd218519ba63746f990d3cca183a782`
- **Vocal H3 (`h3_wav2vec2_joint_crema_ravdess`)**: `model/experiment_h/h3_wav2vec2_joint_crema_ravdess/model.safetensors`
  - SHA-256: `15aaf9c0c9de63c9726e9baa6274d6b817bf1d4cb0ebfc1c6f3c56adae0bc896`
