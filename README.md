# 🧠 ASD Adaptive Learning System

A real-time personalized learning platform for children with **Autism Spectrum Disorder (ASD)**.  
Detects facial emotions via webcam using a trained CNN model and automatically adapts learning content — difficulty, tone, and pace — in real time.

---

## ✨ Features

- 😊 Real-time facial emotion detection (FER2013 CNN — 7 emotions)
- 🎯 Attention score calculated from detected emotion
- ⚡ Rule-based contextual content selection (Visual / Calm / Break modes)
- 📊 Live monitoring dashboard with Chart.js
- 🔐 User authentication (register, login, session management)
- 🔊 Voice tone analysis — Wav2Vec2 (Phase 2)
- 📈 Deep Knowledge Tracing — LSTM (Phase 2)
- 📁 Session logging and CSV export

---

## 🚀 Performance Optimizations

| Issue | Fix Applied |
|---|---|
| FPS stuck at ~10 | Frame-skip (every 2nd frame), downscale for detection, buffer=1 |
| Flickering predictions | 7-frame majority-vote smoothing buffer |
| Low confidence | Softmax temperature scaling + min 40% confidence gate |
| Model loading slow | Loaded once at startup + warm-up call |
| High CPU usage | `time.sleep(0.01)` yield + threaded capture |

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| Emotion Model | CNN — FER2013 (TensorFlow/Keras) |
| Face Detection | OpenCV Haar Cascade |
| Backend | Flask (Python) REST API |
| Authentication | Flask-Bcrypt + Flask-SQLAlchemy |
| Frontend | HTML · CSS · Chart.js |
| Smoothing | Majority vote (collections.deque) |
| Threading | Python threading + Lock |

---

## 📁 Project Structure

```
Adaptive-Learning/
│
├── backend/                        ← Flask app + core logic
│   ├── app.py                      ← Main Flask app (routes, camera, ML inference)
│   ├── auth.py                     ← Authentication (login, register, sessions)
│   ├── config.py                   ← Single source of truth for all constants
│   └── content_selector.py         ← Rule-based content recommendations
│
├── training/                       ← Model training scripts
│   ├── train_cnn.py                ← Custom CNN (48×48 grayscale, 3 conv blocks)
│   └── train_mobilenet.py          ← MobileNetV2 transfer learning (96×96 RGB)
│
├── dataset/                        ← FER-2013 filtered dataset + utilities
│   ├── fer2013/                    ← Image data (gitignored)
│   │   ├── train/                  ←   7 emotion class folders
│   │   └── test/                   ←   7 emotion class folders
│   ├── dataset_loader.py           ← Lists available emotion classes
│   ├── dataset_stats.py            ← Class distribution + imbalance analysis
│   └── split_dataset.py            ← Creates 80/20 train/test split
│
├── model/                          ← Trained model output (gitignored)
│   └── emotion_model.h5            ← Saved Keras model (~27 MB)
│
├── templates/                      ← Jinja2 HTML templates
│   ├── index.html                  ← Main dashboard (emotion, attention, DKT)
│   ├── login.html                  ← Login page
│   └── register.html               ← Registration page
│
├── static/                         ← Static frontend assets
│   └── style.css                   ← Shared stylesheet
│
├── tools/                          ← Standalone test/debug utilities
│   ├── camera_test.py              ← Camera connectivity test
│   ├── webcam.py                   ← Simple webcam mirror
│   ├── face_detection.py           ← Haar Cascade face detection test
│   └── attention_tracker.py        ← Standalone emotion + attention GUI
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ How to Run

### 1. Clone the repo
```bash
git clone https://github.com/YourName/Adaptive-Learning.git
cd Adaptive-Learning
```

### 2. Download large files (model + dataset)
🔗 **[Google Drive — emotion_model.h5 + FER2013 Dataset](PASTE_DRIVE_LINK_HERE)**

Place them:
- `model/emotion_model.h5`
- `dataset/fer2013/train/<emotion>/`

### 3. Create and activate virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac / Linux
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run
```bash
cd backend
python app.py
```

Open **http://127.0.0.1:5000** → Register → Login → Click **▶ Start Session**

---

## 👥 Team

| Name | Role |
|---|---|
| Naresh Kumar | Problem Statement & Objectives |
| Tanish Dogra | Literature Survey |
| Arun Kumar | System Design Methodology |
| Souvik | Implementation & Live Demo |

---

## 🏫 Institution

**NITTE Meenakshi Institute of Technology**  
Department of Information Science & Engineering  
Project Phase II · March 2026
