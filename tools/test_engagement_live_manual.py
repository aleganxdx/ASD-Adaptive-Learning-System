"""
Manual Live Adult Engagement Functional Verification (Phase J17)

Functional smoke test only for consenting adult team members.
Does NOT assign ground-truth psychological engagement labels.
Do NOT collect recordings from children.

Usage:
  python tools/test_engagement_live_manual.py --seconds 3
"""

import argparse
import os
import sys
import tempfile
import time

import cv2
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from emotion_engine import predict_emotion_canonical
from voice_engine import predict_voice_emotion_canonical
from multimodal import EngagementTemporalSmoother, canonical_unavailable, estimate_engagement_canonical


def main():
    parser = argparse.ArgumentParser(description="Manual live adult engagement functional check")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()

    try:
        import sounddevice as sd
    except ImportError:
        print("sounddevice not installed. Install with: pip install sounddevice")
        return

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print(f"Cannot open webcam index {args.camera_index}")
        return

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    smoother = EngagementTemporalSmoother(method="ema", alpha=0.35, window_size=5)
    audio = sd.rec(int(args.seconds * 16000), samplerate=16000, channels=1, dtype="float32")
    face_obs = canonical_unavailable("f2", "no_face_detected")
    t_end = time.time() + args.seconds
    while time.time() < t_end:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.3, 4, minSize=(30, 30))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            face_obs = predict_emotion_canonical(frame[y : y + h, x : x + w], signal_quality=0.85)
    sd.wait()
    cap.release()

    fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(tmp_wav, audio, 16000)
        voice_obs = predict_voice_emotion_canonical(tmp_wav)
        eng = estimate_engagement_canonical(
            face_available=face_obs["available"],
            face_emotion=face_obs["predicted_emotion"],
            face_confidence=face_obs["confidence"],
            voice_available=voice_obs["available"],
            voice_emotion=voice_obs["predicted_emotion"],
            voice_confidence=voice_obs["confidence"],
            task_accuracy=80.0,
            interaction_score=100.0,
        )
        smoothed = smoother.update(eng["engagement_score"], "manual_adult_session")
        print("Facial:", face_obs)
        print("Vocal:", voice_obs)
        print("Engagement:", eng)
        print("Smoothed EMA:", smoothed)
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


if __name__ == "__main__":
    main()
