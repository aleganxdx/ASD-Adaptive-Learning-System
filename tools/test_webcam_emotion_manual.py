"""Manual physical webcam smoke-test script for consenting adult team members.

Tests live camera frames using the production Haar detector and emotion_engine.py
without replacing model/emotion_model.h5 (override via EMOTION_MODEL_PATH).

Usage (from project root):
    set EMOTION_MODEL_PATH=d:\projects\ASD-main\model\experiment_f\joint_fer_kdef_75_25\best_model.h5
    python tools/test_webcam_emotion_manual.py

Controls:
  Press '1'=Neutral, '2'=Happy, '3'=Angry, '4'=Sad, '5'=No-Face to log a test observation.
  Press 'q' to quit and print summary.
Does NOT save any video or identifiable facial images.
"""

import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from emotion_engine import predict_emotion  # noqa: E402


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        print("[ERROR] No physical webcam detected. Mark live webcam verification as pending.")
        return

    haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    expected_map = {ord("1"): "Neutral", ord("2"): "Happy", ord("3"): "Angry", ord("4"): "Sad", ord("5"): "No-Face"}
    logs = []
    print("Webcam opened. Press 1=Neutral, 2=Happy, 3=Angry, 4=Sad, 5=No-Face to record; 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = haar.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=4, minSize=(30, 30))
        det_ok = len(faces) > 0
        emotion, conf = (None, 0.0)
        if det_ok:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            emotion, conf = predict_emotion(frame[y : y + h, x : x + w])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 230, 118), 2)
            cv2.putText(frame, f"{emotion} ({conf:.1f}%)", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 118), 2)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        cv2.imshow("Manual Emotion Smoke Test (q to quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in expected_map:
            entry = {
                "expected": expected_map[key],
                "detected": det_ok,
                "predicted": emotion,
                "confidence": conf,
                "latency_ms": round(lat_ms, 2),
            }
            logs.append(entry)
            print("Recorded:", entry)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nRecorded {len(logs)} observations (no images/video stored).")


if __name__ == "__main__":
    main()
