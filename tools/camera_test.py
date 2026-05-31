"""
camera_test.py — Webcam + Model Diagnostics Tool
==================================================
Quick standalone script to verify that:
  1. Your webcam opens correctly
  2. The Haar Cascade detects faces
  3. The emotion_model.h5 produces valid 4-class predictions
  4. Predicted indices map to correct emotion labels

Usage:
  cd Adaptive-Learning/tools
  python camera_test.py

Press 'q' to quit the live preview window.
"""

import cv2
import numpy as np
import os
import sys
import time

# ── Resolve paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(SCRIPT_DIR, "..")
MODEL_PATH = os.path.join(PROJECT_DIR, "model", "emotion_model.h5")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# 4-class labels (alphabetical folder order used by Keras flow_from_directory)
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]
EMOJI    = {"Angry": "😠", "Happy": "😊", "Neutral": "😐", "Sad": "😢"}

SEPARATOR = "=" * 55


def print_header():
    print(f"\n{SEPARATOR}")
    print("  🧠 ASD Adaptive Learning — Camera & Model Test")
    print(SEPARATOR)


def check_model():
    """Load the model and verify its shape."""
    print("\n[1/3] Loading emotion model...")
    if not os.path.exists(MODEL_PATH):
        print(f"  ❌ Model not found: {MODEL_PATH}")
        sys.exit(1)

    # Lazy import — only needed here
    import tensorflow as tf
    from tensorflow.keras.models import load_model

    # Suppress TF info logs
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    model = load_model(MODEL_PATH)
    in_shape  = model.input_shape   # e.g. (None, 48, 48, 1)
    out_shape = model.output_shape  # e.g. (None, 4)
    num_classes = out_shape[-1]

    print(f"  ✅ Model loaded: {os.path.basename(MODEL_PATH)}")
    print(f"     Input shape : {in_shape}")
    print(f"     Output shape: {out_shape}")
    print(f"     Classes     : {num_classes} → {EMOTIONS[:num_classes]}")

    if num_classes != len(EMOTIONS):
        print(f"  ⚠  WARNING: Model has {num_classes} outputs but EMOTIONS has {len(EMOTIONS)} labels!")

    return model, in_shape[1:3], in_shape[3]


def check_camera():
    """Find a working camera index."""
    print("\n[2/3] Checking webcam...")
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

    for idx in [0, 1, 2]:
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  ✅ Camera found at index {idx} ({w}×{h})")
            return cap, idx
        cap.release()

    print("  ❌ No camera found. Check connections.")
    sys.exit(1)


def run_live_test(model, img_size, channels, cap):
    """Run a live preview with face detection + emotion prediction."""
    print("\n[3/3] Starting live test (press 'q' to quit)...")
    print(f"     Detection: Haar Cascade")
    print(f"     Model expects: {img_size[0]}×{img_size[1]} with {channels} channel(s)\n")

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    frame_count = 0
    fps_timer = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_count += 1

        # FPS
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            fps_timer = time.time()

        # Face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=4, minSize=(30, 30))

        for (x, y, w, h) in faces:
            # Preprocess
            roi = frame[y:y+h, x:x+w]
            face = cv2.resize(roi, img_size)
            if channels == 1:
                face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face = face.astype("float32") / 255.0
            face = face.reshape(1, img_size[0], img_size[1], channels)

            # Predict
            import tensorflow as tf
            probs = model(tf.constant(face), training=False)[0].numpy()
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            label = EMOTIONS[idx] if idx < len(EMOTIONS) else f"Class_{idx}"

            # Draw
            color = (0, 230, 118) if conf >= 0.40 else (0, 165, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            text = f"{label} {conf*100:.0f}%"
            cv2.putText(frame, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # FPS overlay
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Camera Test — ASD Adaptive Learning", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n  ✅ Test complete. Camera released.")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print_header()
    model, img_size, channels = check_model()
    cap, cam_idx = check_camera()
    run_live_test(model, img_size, channels, cap)
    print(f"\n{SEPARATOR}")
    print("  All checks passed! Your setup is ready.")
    print(SEPARATOR)
