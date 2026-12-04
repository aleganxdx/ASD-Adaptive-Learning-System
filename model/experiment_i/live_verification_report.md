# Experiment I Physical Webcam & Microphone Verification Status

- **Status**: **Pending manual execution** (automated agent session has no interactive consenting adult participant in front of physical camera/mic).
- **Script**: `tools/test_multimodal_live_manual.py`
- **Manual Execution Instructions** (for consenting adult team members only):
  ```bash
  python tools/test_multimodal_live_manual.py --seconds 3 --camera-index 0
  ```
- **Functional Cases to Verify Manually**:
  1. Congruent Happy, Neutral, Angry, Sad expressions + speech.
  2. Facial expression without speech (`voice_available=False` fallback to face).
  3. Speech without visible face (`face_available=False` fallback to voice).
  4. Contradictory face/voice, low lighting, background noise, webcam obstruction, mic silence (`available=False` when both unavailable).
