# Experiment H: Voice Emotion Recognition Baseline Audit (Phase H0 & H1)

## 1. Phase H0 — Existing Voice Emotion Pipeline Audit

### 1.1 Production Model & Loading Path
- **File**: `backend/voice_engine.py`
- **Feature Flag**: `ENABLE_REAL_WAV2VEC2 = True` (`backend/config.py`)
- **Hugging Face Checkpoint**: `superb/wav2vec2-base-superb-er`
- **Model Architecture**: `wav2vec2` (`hidden_size = 768`, `num_hidden_layers = 12`)
- **Original Training Provenance**: Fine-tuned from `facebook/wav2vec2-base` on **IEMOCAP** (Interactive Emotional Dyadic Motion Capture) under the **SUPERB** Emotion Recognition (ER) 4-class protocol (`id2label = {0: 'neu', 1: 'hap', 2: 'ang', 3: 'sad'}`).
- **Loading Mechanism**: `transformers.pipeline("audio-classification", model="superb/wav2vec2-base-superb-er", device=0 if torch.cuda.is_available() else -1)` (lazy-loaded singleton in `get_voice_classifier()`).

### 1.2 Label Mapping & Supported Classes
- `ALLOWED_EMOTIONS = ["happy", "neutral", "sad", "angry"]`
- `LABEL_MAP` in `backend/voice_engine.py`:
  - `neu`, `neutral` -> `"neutral"`
  - `ang`, `angry`, `anger` -> `"angry"`
  - `hap`, `happy`, `happiness` -> `"happy"`
  - `sad`, `sadness` -> `"sad"`
  - Unknown labels default to `"neutral"`.

### 1.3 Audio Preprocessing & Inference Contract
In `predict_voice_emotion(audio_path)`:
1. Reads audio via `soundfile.read(audio_path)` (`data, samplerate`).
2. Empty audio (`len(data) == 0`) triggers `_predict_mock()` with `fallback=True`.
3. Stereo/multi-channel audio (`data.ndim > 1`) is averaged to mono via `np.mean(data, axis=1)`.
4. Resampling: if `samplerate != 16000`, resamples via `librosa.resample(data.astype(np.float32), orig_sr=samplerate, target_sr=16000)`.
5. Calls `classifier(data)` and maps `preds[0]["label"]` through `LABEL_MAP`, returning `{"emotion": emotion, "confidence": round(confidence, 2), "fallback": False}`.
6. **Gaps / Observations**: No minimum/maximum duration clamping, no silence trimming, no peak/RMS normalization beyond raw float conversion, and `confidence` is rounded to 2 decimal places (`round(score * 100.0, 2)` or `round(score, 2)` depending on pipeline score scale — observed values in `eval_reports/voice_emotion_predictions.csv` are 0–100 percentages such as `100.0`, `94.0`, `99.0`).

### 1.4 Existing CREMA-D Evaluation Baseline
- **Evaluation Script**: `tools/eval_voice_emotion.py` (`CLASS_NAMES = ["angry", "happy", "neutral", "sad"]`)
- **Downloader Reference**: `download_cremad.py` originally pulled `cfahlgren1/crema-d` (`split="train"`) and held out the last 18 actors (`actors[-18:]`).
- **Held-out Actors (`1074`–`1091`, 18 speakers)** verified from `eval_reports/voice_emotion_predictions.csv` (`971` rows):
  - `1074, 1075, 1076, 1077, 1078, 1079, 1080, 1081, 1082, 1083, 1084, 1085, 1086, 1087, 1088, 1089, 1090, 1091`
- **Local Data Status**: `eval_data/voice/` and `eval_data/voice_manifest.csv` are not currently present in `d:\projects\ASD-main` (the CSV paths in `eval_reports/voice_emotion_predictions.csv` point to an earlier workstation directory). Full CREMA-D must be re-acquired and the exact 18-speaker held-out split (`1074`–`1091`) reconstructed.
- **Recorded Baseline Metrics** (`eval_reports/voice_emotion_classification_report.txt`):
  - Samples: `971` (`0` fallbacks, `0` inference errors)
  - Accuracy: `43.56%`
  - Macro-F1: `0.38` (Macro P=`0.50`, R=`0.43`)
  - Weighted-F1: `0.39` (Weighted P=`0.50`, R=`0.44`)
  - Per-class recall: Angry `0.94` (237/252), Happy `0.10` (26/252), Neutral `0.15` (33/215), Sad `0.50` (127/252)
  - Severe Angry bias: `204` Happy clips and `143` Neutral clips were misclassified as Angry.

---

## 2. Phase H1 — Hardware, Environment & Compute Audit

### 2.1 Observed Environment (`2026-11-27`)
- **OS**: Windows 10 (`10.0.26200-SP0`)
- **Python**: `3.10.0` (`C:\Users\souvi\AppData\Local\Programs\Python\Python310\python.exe`)
- **CPU**: 16 logical cores
- **RAM**: `7.69 GB` total, **`0.76 GB` available** at inspection time
- **Disk (`d:\projects\ASD-main`)**: `175.37 GB` free / `239.26 GB` total
- **GPU Driver**: `NVIDIA GeForce RTX 3050 ...` (4,096 MiB VRAM, Driver `581.95`, CUDA `13.0` reported by `nvidia-smi`)
- **Installed Python Packages**:
  - `torch`: `2.2.2+cpu` (**`torch.cuda.is_available() == False`**, `torch.version.cuda == None`)
  - `torchaudio`: **NOT INSTALLED**
  - `transformers`: `4.40.0`
  - `datasets`: **NOT INSTALLED**
  - `librosa`: `0.11.0`
  - `soundfile`: `0.13.1`
  - `scipy`: `1.15.3`
  - `sklearn`: `1.7.2`
  - `numpy`: `1.24.3`
  - `pandas`: `2.3.3`

### 2.2 Compute Blocker & Safe Configuration Assessment
1. **CUDA PyTorch Missing**: Although the system has an RTX 3050 (4 GB VRAM), the installed `torch` build is CPU-only (`2.2.2+cpu`). Full or partial transformer fine-tuning (H2/H3) on CPU across ~6,000+ audio clips is impractically slow and risks OOM.
2. **Tight Available System RAM (`0.76 GB` free)**: With 7.69 GB total RAM and <1 GB currently free, loading Wav2Vec2 + optimizer states + audio batches could trigger paging or MemoryError unless memory is freed or batching/feature-caching is strictly bounded.
3. **Recommended Safe Paths**:
   - **Option A (GPU Fine-Tuning — Recommended for H2/H3)**: Install CUDA-enabled `torch` + `torchaudio` (e.g., `cu121`/`cu124`) for the RTX 3050, free system RAM, and run H1–H3 with `fp16=True`, `batch_size=4`, `gradient_accumulation_steps=4`, `max_duration=4.0s`, and gradient checkpointing.
   - **Option B (CPU-Safe Fallback — No Torch Reinstall)**: Acquire CREMA-D + RAVDESS, reproduce the baseline evaluation (H5), and execute **H1 (`wav2vec2_crema_frozen`)** by caching frozen Wav2Vec2 pooled embeddings once to disk and training the lightweight linear/MLP head on CPU (fast and <500 MB RAM), while deferring backbone fine-tuning (H2/H3) until CUDA PyTorch is available.
