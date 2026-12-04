# Experiment J Adult Functional Verification Status

- **Status**: **Pending manual execution** (automated agent session has no interactive consenting adult participant in front of physical webcam/microphone).
- **Script**: `tools/test_engagement_live_manual.py`
- **Manual Execution Instructions** (consenting adult team members only; never collect recordings from children):
  ```bash
  python tools/test_engagement_live_manual.py --seconds 3 --camera-index 0
  ```
- **Functional Cases**: screen-directed vs averted gaze, Neutral expression, silent task completion, voluntary pause, webcam obstruction, slow-correct vs fast-incorrect responses.
