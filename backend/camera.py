"""
camera.py — Two-Thread Camera Pipeline (Optimized)
=====================================================
Handles webcam capture and frame processing.

Architecture:
  Thread 1 (capture_thread):  reads frames at full speed, stores ONLY latest
  Thread 2 (process_thread):  picks up latest frame, does detection + CNN + encode

Performance optimizations applied:
  - Face detection + CNN only run every FRAME_SKIP frames (not every frame)
  - JPEG encoding only runs every ENCODE_SKIP processed frames
  - Cached last-known frame_b64 is reused between encodes
  - Lower resolution (320×240) reduces per-frame work
  - Smaller detection scale (0.4) speeds up Haar cascade
"""

import cv2
import numpy as np
import threading
import time
import sys
import base64
import os
import collections

from config import (
    EMOTION_EMOJI, CONTENT_MAP, ATTENTION_MAP,
    FRAME_SKIP, SMOOTH_WINDOW,
    DETECTION_SCALE, CASCADE_SCALE, CASCADE_NEIGHBORS, CASCADE_MIN_SIZE,
    ATTENTION_WINDOW, ENCODE_SKIP, JPEG_QUALITY,
    DETECTOR_TYPE, CAMERA_WIDTH, CAMERA_HEIGHT,
)
# Load DNN face detector if configured
if DETECTOR_TYPE == "dnn":
    # Model files expected in backend/models/
    prototxt_path = os.path.join(os.path.dirname(__file__), "models", "face_detector.prototxt")
    model_path = os.path.join(os.path.dirname(__file__), "models", "face_detector.caffemodel")
    if os.path.isfile(prototxt_path) and os.path.isfile(model_path):
        net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
        LOG_DETECT = True
    else:
        print("[WARN] DNN model files missing, falling back to Haar cascade.")
        net = None
        LOG_DETECT = False
else:
    net = None
    LOG_DETECT = False
from emotion_engine import predict_emotion
from gaze_tracker import GazeTracker
from multimodal import engagement_score, fuse_emotion


# ── Shared state & locks ──────────────────────────────────────────────────────
_lock = threading.Lock()

state = {
    "camera_running":  False,
    "face_detected":   False,
    "emotion":         "Neutral",
    "emoji":           "😐",
    "confidence":      0.0,
    "voice_emotion":   "Neutral",
    "voice_confidence": 0.0,
    "voice_observed_at": None,
    "fused_emotion":   "Neutral",
    "gaze_score":      None,
    "gaze_confidence": 0.0,
    "engagement_features": [],
    "task_accuracy":  None,
    "response_time_score": None,
    "interaction_score": None,
    "interaction_observed_at": None,
    "fused_emoji":     "😐",
    "attention":       0,
    "engagement":      "disengaged",
    "content":         CONTENT_MAP["Neutral"],
    "history":         [],
    "session_seconds": 0,
    "engaged_frames":  0,
    "total_frames":    0,
    "alerts":          0,
    "fps":             0.0,
    "frame_b64":       None,
    "points":          0,
    "streak":          0,
    "mastery":         0,
    "difficulty":      "Easy",
}

# Haar cascade loaded once
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

_cam_index    = None       # cached working camera index
_latest_frame = None       # shared between capture and process threads
_frame_lock   = threading.Lock()


# ── Helpers ───────────────────────────────────────────────────────────────────

def compute_attention(attention_deque):
    """Dynamic attention score from rolling window of emotions."""
    if not attention_deque:
        return 0
    total_score = sum(ATTENTION_MAP.get(e, 50) for e in attention_deque)
    return int(round(total_score / len(attention_deque)))


def get_lock():
    """Return the module-level threading lock (used by Flask routes)."""
    return _lock


def get_state():
    """Return the module-level shared state dict (used by Flask routes)."""
    return state


# ── Capture Thread ────────────────────────────────────────────────────────────

def capture_thread(cap):
    """Continuously reads frames, keeping only the latest one (no backlog)."""
    global _latest_frame
    while True:
        with _lock:
            if not state["camera_running"]:
                break
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.005)
            continue
        frame = cv2.flip(frame, 1)
        with _frame_lock:
            _latest_frame = frame


# ── Process Thread ────────────────────────────────────────────────────────────

def process_thread():
    """Processes latest frame: face detection → CNN → encode → state update.

    Key optimization: face detection + CNN only run every FRAME_SKIP frames.
    JPEG encoding only runs every ENCODE_SKIP processed frames.
    Between those, cached values are reused so the loop stays fast.
    """
    global _latest_frame

    emotion_buffer   = collections.deque(maxlen=SMOOTH_WINDOW)
    attention_buffer = collections.deque(maxlen=ATTENTION_WINDOW)
    gaze_tracker = GazeTracker()

    frame_count    = 0
    encode_count   = 0
    last_emotion   = "Neutral"
    last_conf      = 0.0
    last_faces     = []         # cached face rectangles
    cached_b64     = None       # cached JPEG base64 string
    fps_timer      = time.time()
    fps_frames     = 0
    face_found     = False
    gaze_score = None
    gaze_confidence = 0.0

    while True:
        with _lock:
            if not state["camera_running"]:
                break

        # Grab latest frame (non-blocking)
        with _frame_lock:
            frame = _latest_frame
        if frame is None:
            time.sleep(0.005)
            continue

        frame_count += 1
        fps_frames  += 1

        # ── FPS calculation ──────────────────────────────────────────────────
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            fps = fps_frames / elapsed
            fps_timer  = time.time()
            fps_frames = 0
            with _lock:
                state["fps"] = round(fps, 1)

        # ── Heavy work only every FRAME_SKIP frames ──────────────────────────
        if frame_count % FRAME_SKIP == 0:
            # Downscale for face detection
            small   = cv2.resize(frame, (0, 0), fx=DETECTION_SCALE, fy=DETECTION_SCALE)
            gray_sm = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray_sm = cv2.equalizeHist(gray_sm)

            # Choose detector based on config
            if DETECTOR_TYPE == "dnn" and net is not None:
                # DNN face detection (SSD) expects 300x300 input
                dnn_blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
                net.setInput(dnn_blob)
                detections = net.forward()
                faces_sm = []
                h_small, w_small = frame.shape[:2]
                for i in range(detections.shape[2]):
                    confidence = float(detections[0, 0, i, 2])
                    if confidence > 0.5:
                        box = detections[0, 0, i, 3:7] * np.array([w_small, h_small, w_small, h_small])
                        (x, y, x2, y2) = box.astype("int")
                        faces_sm.append((x, y, x2 - x, y2 - y))
                # Map back to original scale
                scale = 1.0 / DETECTION_SCALE
                last_faces = [(int(x * scale), int(y * scale), int(w * scale), int(h * scale))
                              for (x, y, w, h) in faces_sm]
                face_found = len(last_faces) > 0
            else:
                # Haar cascade detection on the downscaled grayscale image
                # Scale minSize proportionally to detection scale
                min_w = max(20, int(CASCADE_MIN_SIZE[0] * DETECTION_SCALE))
                min_h = max(20, int(CASCADE_MIN_SIZE[1] * DETECTION_SCALE))
                faces_sm = face_cascade.detectMultiScale(
                    gray_sm,
                    scaleFactor=CASCADE_SCALE,
                    minNeighbors=CASCADE_NEIGHBORS,
                    minSize=(min_w, min_h),
                )
                scale = 1.0 / DETECTION_SCALE
                last_faces = [(int(x * scale), int(y * scale), int(w * scale), int(h * scale))
                              for (x, y, w, h) in faces_sm] if len(faces_sm) else []
                face_found = len(last_faces) > 0

            # Run CNN prediction if a face was found
            if face_found:
                x, y, w, h = last_faces[0]
                # Clamp ROI to frame bounds
                fh, fw = frame.shape[:2]
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(fw, x + w), min(fh, y + h)
                if x2 > x1 and y2 > y1:
                    color_roi = frame[y1:y2, x1:x2]
                    emotion, conf = predict_emotion(color_roi)
                    if emotion is not None:
                        last_emotion = emotion
                        last_conf    = conf
                        emotion_buffer.append(last_emotion)
                        attention_buffer.append(last_emotion)
            gaze_estimate = gaze_tracker.estimate_screen_gaze(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ) if face_found else None
            gaze_score, gaze_confidence = gaze_estimate if gaze_estimate else (None, 0.0)
            # If no detection on this frame, keep previous face info (cached) and skip CNN.
            # This avoids resetting face_found to False on every non‑processing frame.

        # ── Majority vote smoothing ──────────────────────────────────────────
        if emotion_buffer:
            smoothed = collections.Counter(emotion_buffer).most_common(1)[0][0]
        else:
            smoothed = "Neutral"

        # Note: attention_buffer is fed ONLY inside the FRAME_SKIP block (line 225)
        # when a new CNN prediction actually runs. Do NOT append here — that would
        # flood the buffer with ~30+ copies of the same value per second.

        # ── Dynamic attention score ──────────────────────────────────────────
        with _lock:
            voice_emotion = state.get("voice_emotion")
            voice_confidence = state.get("voice_confidence", 0.0) / 100.0
            voice_seen = state.get("voice_observed_at")
            if voice_seen is None or time.time() - voice_seen > 30:
                voice_confidence = 0.0
            task_accuracy = state.get("task_accuracy")
            response_score = state.get("response_time_score")
            interaction_score = state.get("interaction_score")
            interaction_seen = state.get("interaction_observed_at")
            if interaction_seen is None:
                interaction_score = None
            else:
                interaction_score = max(
                    0.0,
                    float(interaction_score or 0.0)
                    * max(0.0, 1.0 - (time.time() - interaction_seen) / 120.0),
                )
        engagement_value, engagement_features = engagement_score(
            face_emotion=smoothed,
            face_confidence=last_conf / 100.0,
            voice_emotion=voice_emotion,
            voice_confidence=voice_confidence,
            gaze_score=gaze_score,
            gaze_confidence=gaze_confidence,
            task_accuracy=task_accuracy,
            response_time_score=response_score,
            interaction_score=interaction_score,
        )
        attention = engagement_value if engagement_value is not None else compute_attention(attention_buffer)
        engagement = "engaged" if attention >= 50 else "disengaged"
        fused_emotion = fuse_emotion(
            smoothed, last_conf / 100.0, voice_emotion, voice_confidence
        )
        
        # Decide difficulty and content dynamically based on emotion and attention
        if smoothed == "Sad":
            difficulty = "Easy"
            content = CONTENT_MAP["Sad"].copy()
        elif smoothed == "Angry":
            difficulty = "Easy"
            content = CONTENT_MAP["Angry"].copy()
        else:
            # Visual mode: difficulty scales with attention
            if attention < 40:
                difficulty = "Easy"
                content = {
                    "title": "Visual Flashcards",
                    "mode": "visual",
                    "difficulty": "Easy",
                    "desc": "Simple shape & colour matching. Let's rebuild focus! 🎨"
                }
            elif attention >= 75:
                difficulty = "Hard"
                content = {
                    "title": "Simple Quiz",
                    "mode": "visual",
                    "difficulty": "Hard",
                    "desc": "A fun trivia quiz to challenge your skills! Great job! 🧠"
                }
            else:
                difficulty = "Medium"
                content = {
                    "title": "Reading & Matching",
                    "mode": "visual",
                    "difficulty": "Medium",
                    "desc": "Structured shapes and pattern matching. Nice, steady focus! 🔷"
                }

        # ── Encode to base64 only every ENCODE_SKIP frames ───────────────────
        encode_count += 1
        if encode_count % ENCODE_SKIP == 0:
            display = frame.copy()
            for (x, y, w, h) in last_faces:
                color = (0, 230, 118) if attention >= 50 else (0, 165, 255)
                cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)
                label = f"{smoothed} | {last_conf:.0f}% | Attn:{attention}%"
                cv2.putText(display, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Removed FPS overlay from the image to avoid duplicate display.
            # The FPS is already shown in the UI label (camRec).
            _, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            cached_b64 = base64.b64encode(buf).decode("utf-8")

        # ── Update shared state ──────────────────────────────────────────────
        with _lock:
            state["face_detected"]  = face_found
            state["emotion"]        = smoothed
            state["emoji"]          = EMOTION_EMOJI.get(smoothed, "😐")
            state["fused_emotion"]  = fused_emotion
            state["fused_emoji"]    = EMOTION_EMOJI.get(fused_emotion, "😐")
            state["confidence"]     = last_conf
            state["attention"]      = attention
            state["engagement"]     = engagement
            state["gaze_score"]     = gaze_score
            state["gaze_confidence"] = gaze_confidence
            state["engagement_features"] = engagement_features
            state["content"]        = content
            state["difficulty"]     = difficulty
            state["frame_b64"]      = cached_b64
            state["total_frames"]  += 1
            if engagement == "engaged":
                state["engaged_frames"] += 1
            # Throttle alerts
            if attention < 35 and face_found and (state["total_frames"] % 150 == 0):
                state["alerts"] += 1
            hist = state["history"]
            hist.append({"emotion": smoothed, "attention": attention})
            if len(hist) > 30:
                hist.pop(0)

            # Session accumulation metrics for teacher analytics
            if "attention_scores" not in state:
                state["attention_scores"] = []
            if "emotion_counts" not in state:
                state["emotion_counts"] = {"Happy": 0, "Neutral": 0, "Sad": 0, "Angry": 0}
            
            if frame_count % FRAME_SKIP == 0:
                state["attention_scores"].append(attention)
                if smoothed in state["emotion_counts"]:
                    state["emotion_counts"][smoothed] += 1

        time.sleep(0.002)  # yield CPU briefly

    with _lock:
        state["camera_running"] = False
    gaze_tracker.close()
    print("[INFO] Process thread ended.")


# ── Pipeline Launcher ─────────────────────────────────────────────────────────

def start_camera_pipeline():
    """Opens camera and starts capture + process threads."""
    global _cam_index, _latest_frame
    _latest_frame = None

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

    indices = [_cam_index] if _cam_index is not None else []
    for idx in [1, 0]:
        if idx not in indices:
            indices.append(idx)

    cap = None
    for idx in indices:
        print(f"[INFO] Trying camera index {idx} (backend={backend})...")
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            _cam_index = idx
            print(f"[INFO] Camera opened at index {idx}")
            break
        else:
            cap.release()
            cap = None

    if cap is None:
        print("[ERROR] No camera found.")
        with _lock:
            state["camera_running"] = False
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Start both threads
    threading.Thread(target=capture_thread, args=(cap,), daemon=True).start()
    threading.Thread(target=process_thread, daemon=True).start()
    print("[INFO] Camera pipeline started (capture + process threads).")


def session_timer():
    """Increments session_seconds every second while camera is running."""
    while True:
        time.sleep(1)
        with _lock:
            if not state["camera_running"]:
                break
            state["session_seconds"] += 1
