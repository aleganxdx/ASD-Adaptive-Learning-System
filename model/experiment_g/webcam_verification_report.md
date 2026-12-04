# Experiment G — Physical Webcam Verification Report

**Status**: **PENDING** (headless execution environment; physical camera smoke test not executed).

## Manual Verification Script & Instructions

Use [test_webcam_emotion_manual.py](file:///d:/projects/ASD-main/tools/test_webcam_emotion_manual.py) with consenting adult project team members only (do not collect children's facial data or store identifiable video):

```bash
set EMOTION_MODEL_PATH=d:\projects\ASD-main\model\experiment_f\joint_fer_kdef_75_25\best_model.h5
python tools/test_webcam_emotion_manual.py
```

Checklist to record during manual run:
- Posed expressions: Neutral (`1`), Happy (`2`), Angry (`3`), Sad (`4`), Temporary absence (`5`).
- Conditions: Normal indoor lighting, low lighting, moderate head rotation, glasses/partial occlusion, continuous operation.
