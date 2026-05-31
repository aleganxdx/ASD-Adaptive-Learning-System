import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

# ── 1. CONFIGURATION ──────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "emotion_model.h5")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# The 4 classes matching the trained model output order
EMOTIONS = ["Angry", "Happy", "Neutral", "Sad"]

# ── 2. LOAD AI MODELS ─────────────────────────────────────────────────────────
print("Loading face detector and emotion model (this may take a few seconds)...")
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
model = load_model(MODEL_PATH)

# ── 3. HELPER FUNCTION ────────────────────────────────────────────────────────
def get_attention(emotion):
    """Maps emotion to attention status."""
    if emotion in ["happy", "neutral"]:
        return "Engaged", (0, 255, 0)      # Green for Engaged
    else:
        return "Distracted", (0, 0, 255)   # Red for Distracted

# ── 4. WEBCAM LOOP ────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Could not open webcam.")
    exit()

print("✅ Tracking started! Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    # Flip for a mirror effect
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30)
    )
    
    for (x, y, w, h) in faces:
        # Extract and preprocess the face region
        roi_gray = gray[y:y+h, x:x+w]
        roi_resized = cv2.resize(roi_gray, (48, 48))
        roi_normalized = roi_resized.astype('float32') / 255.0
        roi_reshaped = np.reshape(roi_normalized, (1, 48, 48, 1))
        
        # Predict the emotion
        prediction = model.predict(roi_reshaped, verbose=0)
        emotion = EMOTIONS[int(np.argmax(prediction))]
        
        # Map emotion to attention status
        status, color = get_attention(emotion)
        
        # Draw bounding box and labels
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"Emotion: {emotion.capitalize()}", (x, y - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Status: {status}", (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Display the result
    cv2.imshow('Attention Tracker', frame)
    
    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
