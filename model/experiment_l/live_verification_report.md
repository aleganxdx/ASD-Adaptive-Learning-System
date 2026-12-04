# Experiment L Physical Hardware Verification Status

- **Status**: **Pending manual verification** (no interactive consenting adult participant in front of physical webcam/mic during automated run).
- **Commands for Consenting Adult Team Members**:
  ```powershell
  python tools/test_webcam_emotion_manual.py
  python tools/test_microphone_emotion_manual.py
  python tools/test_multimodal_live_manual.py --seconds 3
  python tools/test_engagement_live_manual.py --seconds 3
  python tools/test_adaptive_learning_live_manual.py
  ```
