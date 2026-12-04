# LearnAdapt API Reference (Updated for UI/UX Overhaul)

## Authentication & Linking
- `POST /register`, `POST /login`, `GET /logout`, `GET /me`
- `POST /api/link_child`, `POST /api/assign_student`

## Student Learning & Multimodal Endpoints
- `GET /start_camera`, `GET /stop_camera`, `GET /get_state`
- `POST /api/voice-emotion` (multipart `audio`, returns `voice_emotion`, `fused_emotion`, `attention`, `engagement`, `fallback`)
- `GET /api/question/next` (Mastery-Constrained Thompson Sampling)
- `POST /api/question/submit` (`question_id`, `selected_answer`, `response_time_ms` -> BKT update + binary reward `1.0/0.0`)

## Parent Dashboard Endpoints
- `GET /api/parent/children`, `GET /api/parent/child/<child_id>`
- `GET /api/parent/progress/<child_id>`, `GET /api/parent/sessions/<child_id>`, `GET /api/parent/badges/<child_id>`
- `GET /api/parent/analytics/<child_id>?range=daily|weekly|monthly|all` (date-filtered sessions, difficulty breakdown, topic mastery, qualified engagement summary, rule-based observations)
- `GET /api/parent/report/<child_id>/csv?range=...` (CSV download with formula-injection protection)

## Teacher Dashboard Endpoints
- `GET /api/teacher/children`, `GET /api/teacher/child/<child_id>`, `GET /api/teacher/analytics`, `GET /api/teacher/sessions/<child_id>`
- `GET /api/teacher/topic-analytics` (student × topic mastery heatmap, topic accuracy, missed questions)
- `GET / POST /api/teacher/notes/<child_id>`, `PUT / DELETE /api/teacher/notes/<child_id>/<note_id>` (private teacher notes)
- `GET / POST /api/teacher/questions` (teacher-authorized question bank listing, search, and custom question creation)
- `GET /api/teacher/report/<child_id>/csv?range=...` (CSV download)
