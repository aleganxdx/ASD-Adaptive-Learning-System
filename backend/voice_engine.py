"""
voice_engine.py — Wav2Vec2 Voice Emotion Analysis Engine
=========================================================
Encapsulates Wav2Vec2 audio loading, preprocessing, and prediction.
Features robust fallbacks to dynamic heuristics if models are unavailable.
"""

import os
import numpy as np

# Cache the loaded classifier pipeline
_classifier = None

def get_voice_classifier():
    """Initialises and caches the Wav2Vec2 pipeline."""
    global _classifier
    if _classifier is not None:
        return _classifier
        
    try:
        from config import ENABLE_REAL_WAV2VEC2
        if not ENABLE_REAL_WAV2VEC2:
            print("[INFO] Real Wav2Vec2 voice classifier is disabled in config.py (using mock fallback).")
            _classifier = "MOCK"
            return _classifier
    except Exception:
        pass
        
    # Check if transformers can be loaded
    try:
        from transformers import pipeline
        import torch
        
        device = 0 if torch.cuda.is_available() else -1
        print(f"[INFO] Loading Wav2Vec2 voice emotion model (device={device})...")
        
        # superb/wav2vec2-base-superb-er is standard and outputs neu, ang, hap, sad
        _classifier = pipeline(
            "audio-classification",
            model="superb/wav2vec2-base-superb-er",
            device=device
        )
        print("[INFO] Wav2Vec2 voice classifier ready.")
    except Exception as e:
        print(f"[WARNING] Could not load Wav2Vec2 classifier pipeline: {e}")
        _classifier = "MOCK"
        
    return _classifier


def predict_voice_emotion(audio_path, face_emotion=None):
    """Full audio pipeline: load → resample → Wav2Vec2 predict → map emotion.

    Allowed outputs: happy, neutral, sad, angry.
    
    Args:
        audio_path (str): Absolute path to the WAV file.
        face_emotion (str, optional): Current face emotion for bias in mock fallback.
        
    Returns:
        dict: {"emotion": str, "confidence": float}
    """
    classifier = get_voice_classifier()
    
    ALLOWED_EMOTIONS = ["happy", "neutral", "sad", "angry"]
    
    LABEL_MAP = {
        "neu": "neutral",
        "neutral": "neutral",
        "ang": "angry",
        "angry": "angry",
        "anger": "angry",
        "hap": "happy",
        "happy": "happy",
        "happiness": "happy",
        "sad": "sad",
        "sadness": "sad"
    }
    
    if classifier == "MOCK":
        res = _predict_mock(face_emotion)
        res["fallback"] = True
        return res
        
    try:
        import soundfile as sf
        data, samplerate = sf.read(audio_path)
        
        # Guard against empty audio data (0 frames)
        if len(data) == 0:
            print("[WARNING] Audio file contains 0 audio samples. Using safe fallback.")
            res = _predict_mock(face_emotion)
            res["fallback"] = True
            return res
            
        # Convert stereo to mono if necessary
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)
            
        # Wav2Vec2 model requires 16000Hz sampling rate
        if samplerate != 16000:
            import librosa
            data = librosa.resample(data, orig_sr=samplerate, target_sr=16000)
            
        # Inference
        preds = classifier(data)
        if preds and len(preds) > 0:
            top_pred = preds[0]
            raw_label = top_pred["label"].lower()
            confidence = float(top_pred["score"])
            
            emotion = LABEL_MAP.get(raw_label, "neutral")
            if emotion not in ALLOWED_EMOTIONS:
                emotion = "neutral"
                
            return {"emotion": emotion, "confidence": round(confidence, 2), "fallback": False}
            
    except Exception as e:
        print(f"[WARNING] Voice inference failed: {e}. Falling back to safe heuristic.")
        res = _predict_mock(face_emotion)
        res["fallback"] = True
        return res
        
    res = _predict_mock(face_emotion)
    res["fallback"] = True
    return res


def _predict_mock(face_emotion=None):
    """Robust dynamic heuristic fallback for voice prediction."""
    import random
    
    if face_emotion:
        face_emo = face_emotion.lower()
        if face_emo in ["happy", "neutral", "sad", "angry"]:
            # 70% correlation with face emotion during active session
            if random.random() < 0.70:
                return {
                    "emotion": face_emo,
                    "confidence": round(random.uniform(0.65, 0.95), 2),
                    "fallback": True
                }
                
    # Random selection biased towards neutral
    emotions = ["happy", "neutral", "sad", "angry"]
    weights = [0.15, 0.60, 0.15, 0.10]
    emo = random.choices(emotions, weights=weights)[0]
    conf = random.uniform(0.50, 0.85)
    return {"emotion": emo, "confidence": round(conf, 2), "fallback": True}
