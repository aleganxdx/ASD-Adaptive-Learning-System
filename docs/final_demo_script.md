# Final Demonstration Script (8–12 Minutes)

| Time | Segment | What to Show |
|---|---|---|
| 0–1 min | Problem & Objective | Explain non-punitive ASD-considerate adaptive learning separation (academic vs. contextual). |
| 1–2 min | System Architecture | Show [system_architecture.md](file:///d:/projects/ASD-main/docs/system_architecture.md): F2 (CPU) + H3 (CUDA/CPU) + I4 Fusion + BKT + Mastery-Constrained TS. |
| 2–3 min | Student Login & Start | Run `.\start.ps1`, open `http://127.0.0.1:5000`, register/login as student, start session. |
| 3–5 min | Live Multimodal & Engagement | Show live facial (F2), vocal (`/api/voice-emotion`, H3), I4 fused emotion, and canonical engagement (`Unknown` when unavailable). |
| 5–7 min | Adaptive Learning Loop | Submit correct & incorrect answers; show BKT mastery progression, binary reward `1.0/0.0`, and difficulty progression without emotion penalties. |
| 7–9 min | Dashboards & Persistence | Stop session, inspect Student Dashboard, Parent Dashboard, Teacher Dashboard, and persisted SQLite records. |
| 9–10 min | Results & Limitations | Summarize Experiments F–L metrics, dataset scope, and pending controlled learner study. |

## Recovery Procedures
- **Camera/Mic Unavailable**: Learning session, BKT, Thompson Sampling, and dashboards continue operating normally with `Unknown` emotion/engagement indicators.
- **CUDA Unavailable**: `VOICE_DEVICE=auto` or runtime CUDA recovery automatically falls back to CPU.
- **Rollback**: Run `python tools/restore_production_state.py` to restore pre-Experiment L configuration without deleting student progress.
