"""
Manual Microphone Emotion Test Utility (Interactive / Non-Pytest)

Usage:
  python tools/test_microphone_emotion_manual.py --seconds 3
  python tools/test_microphone_emotion_manual.py --wav path/to/sample.wav
  python tools/test_microphone_emotion_manual.py --model model/experiment_h/h3_wav2vec2_joint_crema_ravdess --seconds 3
"""

import argparse
import os
import sys
import tempfile
import time

import soundfile as sf
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.voice_engine import predict_voice_emotion


def record_mic_wav(seconds: float, sample_rate: int = 16000) -> str:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("sounddevice is required for live mic recording (pip install sounddevice).") from exc

    print(f"Recording {seconds:.1f}s of mono audio at {sample_rate} Hz... Speak now!")
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    fd, tmp_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(tmp_path, audio, sample_rate)
    return tmp_path


def predict_with_checkpoint(wav_path: str, model_dir: str) -> dict:
    import librosa
    import numpy as np

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fe = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    inputs = fe(data, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    pred_id = int(probs.argmax())
    return {
        "emotion": model.config.id2label[pred_id],
        "confidence": round(float(probs[pred_id]) * 100.0, 2),
        "probs": {model.config.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)},
        "fallback": False,
    }


def main():
    parser = argparse.ArgumentParser(description="Manual microphone/WAV emotion test")
    parser.add_argument("--wav", default=None, help="Optional existing WAV file instead of live mic")
    parser.add_argument("--seconds", type=float, default=3.0, help="Recording duration in seconds")
    parser.add_argument("--model", default=None, help="Optional Experiment H checkpoint directory")
    args = parser.parse_args()

    cleanup = False
    wav_path = args.wav
    if not wav_path:
        wav_path = record_mic_wav(args.seconds)
        cleanup = True

    try:
        t0 = time.perf_counter()
        if args.model:
            result = predict_with_checkpoint(wav_path, args.model)
        else:
            result = predict_voice_emotion(wav_path)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Result ({elapsed_ms:.1f} ms): {result}")
    finally:
        if cleanup and os.path.exists(wav_path):
            os.remove(wav_path)


if __name__ == "__main__":
    main()
