"""
Manual Live Multimodal Webcam + Microphone Verification Script (Phase I15)

Functional behavior smoke test only — NOT a scientific accuracy benchmark.
Requires physical webcam and microphone access with consenting adult team members.

Usage:
  python tools/test_multimodal_live_manual.py --seconds 3
"""

import argparse
import os
import sys
import tempfile
import time

import cv2
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
import config
from emotion_engine import predict_emotion_canonical
from voice_engine import predict_voice_emotion_canonical
from multimodal import canonical_unavailable, fuse_canonical_emotions


def main():
    parser = argparse.ArgumentParser(description="Manual live webcam + mic multimodal smoke test")
    parser.add_argument("--seconds", type=float, default=3.0, help="Audio capture duration")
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
    print(f"Recording {args.seconds:.1f}s audio + capturing webcam frames... (Press Ctrl+C to abort)")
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
            roi = frame[y : y + h, x : x + w]
            face_obs = predict_emotion_canonical(roi, signal_quality=0.85)
    sd.wait()
    cap.release()

    fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(tmp_wav, audio, 16000)
        t0 = time.perf_counter()
        voice_obs = predict_voice_emotion_canonical(tmp_wav)
        fused = fuse_canonical_emotions(face_obs, voice_obs, strategy="quality_reliability")
        lat_ms = (time.perf_counter() - t0) * 1000.0
        print("Facial:", face_obs)
        print("Vocal:", voice_obs)
        print("Fused:", fused)
        print(f"Voice + Fusion Latency: {lat_ms:.1f} ms")
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


if __name__ == "__main__":
    main()
