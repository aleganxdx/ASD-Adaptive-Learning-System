"""Download a speaker-held-out four-class CREMA-D evaluation set.

Audio is read with Hugging Face decoding disabled and copied as WAV bytes, so
the downloader does not need TorchCodec or FFmpeg to decode/resample clips.
Run with: python download_cremad.py
"""

from collections import Counter
from pathlib import Path
import shutil

from datasets import Audio, load_dataset


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "eval_data" / "voice"
MANIFEST_PATH = ROOT / "eval_data" / "voice_manifest.csv"
EMOTION_MAP = {
    "ANG": "angry",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


def main():
    # Disable automatic decoding: decoder imports can fail when TorchCodec,
    # PyTorch, or FFmpeg DLL versions do not match. Raw bytes preserve WAV data.
    dataset = load_dataset("cfahlgren1/crema-d", split="train")
    dataset = dataset.cast_column("audio", Audio(decode=False))

    required_columns = {"audio", "actor_id", "emotion_code", "source_file"}
    missing = required_columns - set(dataset.column_names)
    if missing:
        raise RuntimeError(f"CREMA-D dataset is missing required columns: {sorted(missing)}")

    actors = sorted(set(dataset["actor_id"]))
    if len(actors) < 2:
        raise RuntimeError(f"Expected multiple speaker IDs, found {len(actors)}")
    test_actors = set(actors[-18:])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    manifest_rows = []

    for item in dataset:
        label = EMOTION_MAP.get(item["emotion_code"])
        if label is None or item["actor_id"] not in test_actors:
            continue

        audio = item["audio"]  # {"bytes": ..., "path": ...}; no decoding
        filename = Path(item["source_file"]).name
        if not filename.lower().endswith(".wav"):
            raise RuntimeError(f"Expected a WAV source filename, got: {filename}")

        output_path = OUTPUT_DIR / label / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = audio.get("bytes")
        cached_path = audio.get("path")
        if raw_bytes is not None:
            output_path.write_bytes(raw_bytes)
        elif cached_path:
            shutil.copyfile(cached_path, output_path)
        else:
            raise RuntimeError(f"No raw audio bytes or cached file path for {filename}")

        counts[label] += 1
        manifest_rows.append((filename, item["actor_id"], label))

    if not manifest_rows:
        raise RuntimeError("No matching clips were saved; check dataset labels and speaker IDs.")

    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as handle:
        handle.write("source_file,actor_id,label\n")
        for filename, actor_id, label in manifest_rows:
            handle.write(f'"{filename}","{actor_id}","{label}"\n')

    print(f"Saved {len(manifest_rows)} audio files to: {OUTPUT_DIR}")
    print(f"Class counts: {dict(sorted(counts.items()))}")
    print(f"Held-out actor IDs ({len(test_actors)}): {', '.join(test_actors)}")
    print(f"Split manifest: {MANIFEST_PATH}")
    print("Original dataset clips were copied without audio decoding or resampling.")


if __name__ == "__main__":
    main()
