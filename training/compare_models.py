"""Compare all trained model experiments and generate a comparison report.

Reads results JSON files from model/experiment_*/ directories and produces:
  - eval_reports/facial_emotion_model_comparison.md   (Markdown report)
  - eval_reports/facial_emotion_model_comparison.csv   (CSV table)

Run:
    python training/compare_models.py
"""

import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
REPORT_DIR = ROOT / "eval_reports"
BASELINE_REPORT = ROOT / "eval_reports" / "facial_emotion_classification_report.txt"


def load_experiment_results():
    """Load all *_results.json from experiment directories."""
    results = []
    for exp_dir in sorted(MODEL_DIR.glob("experiment_*")):
        for results_file in exp_dir.glob("*_results.json"):
            try:
                with open(results_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                data["_source"] = str(results_file)
                data["_dir"] = str(exp_dir)
                results.append(data)
            except Exception as e:
                print(f"  [WARN] Could not load {results_file}: {e}")
    return results


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = load_experiment_results()
    if not results:
        print("No experiment results found in model/experiment_*/")
        return

    print(f"Found {len(results)} experiment result(s)")

    # Build comparison table
    rows = []
    baseline = {
        "Model": "baseline (pre-improvement)",
        "Accuracy": 73.43,
        "Macro-F1": 0.72,
        "Angry Recall": 0.69,
        "Happy Recall": 0.87,
        "Neutral Recall": 0.65,
        "Sad Recall": 0.66,
        "Macro Precision": 0.72,
        "Macro Recall": 0.72,
        "Test Samples": 5212,
        "Best Epoch": "N/A",
        "Notes": "Previous evaluation on test set",
    }
    rows.append(baseline)

    for r in results:
        td = r.get("test_development", {})
        pc = td.get("per_class", {})
        row = {
            "Model": r.get("architecture", "unknown"),
            "Accuracy": round(td.get("accuracy", 0) * 100, 2),
            "Macro-F1": round(td.get("macro_f1", 0), 4),
            "Angry Recall": round(pc.get("angry", {}).get("recall", 0), 4),
            "Happy Recall": round(pc.get("happy", {}).get("recall", 0), 4),
            "Neutral Recall": round(pc.get("neutral", {}).get("recall", 0), 4),
            "Sad Recall": round(pc.get("sad", {}).get("recall", 0), 4),
            "Macro Precision": round(td.get("macro_precision", 0), 4),
            "Macro Recall": round(td.get("macro_recall", 0), 4),
            "Test Samples": td.get("samples", 0),
            "Best Epoch": r.get("config", {}).get("best_epoch", "?"),
            "Notes": f"Trained on {r.get('train_dir', 'N/A')}",
        }
        rows.append(row)

    # CSV
    csv_path = REPORT_DIR / "facial_emotion_model_comparison.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV saved: {csv_path}")

    # Markdown
    md_path = REPORT_DIR / "facial_emotion_model_comparison.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Facial Emotion Model Comparison Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Important Notes\n\n")
        f.write("- The test set (5,212 samples from `dataset/test/`) has been used "
                "in previous model iterations.\n")
        f.write("- Results below are **development metrics**, NOT independent test results.\n")
        f.write("- For a true independent evaluation, a new unseen dataset is required.\n\n")

        f.write("## Comparison Table\n\n")
        f.write("| Model | Accuracy | Macro-F1 | Angry Recall | Happy Recall | "
                "Neutral Recall | Sad Recall |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for row in rows:
            f.write(f"| {row['Model']} | {row['Accuracy']}% | {row['Macro-F1']} | "
                    f"{row['Angry Recall']} | {row['Happy Recall']} | "
                    f"{row['Neutral Recall']} | {row['Sad Recall']} |\n")

        f.write("\n## Detailed Results\n\n")
        for r in results:
            f.write(f"### {r.get('architecture', 'unknown')}\n\n")
            cfg = r.get("config", {})
            f.write(f"- **Train directory**: {r.get('train_dir', 'N/A')}\n")
            f.write(f"- **Epochs run**: {cfg.get('epochs_run', '?')}\n")
            f.write(f"- **Best epoch**: {cfg.get('best_epoch', '?')}\n")
            f.write(f"- **Batch size**: {cfg.get('batch_size', '?')}\n")
            f.write(f"- **Learning rate**: {cfg.get('learning_rate', '?')}\n")
            f.write(f"- **Dropout**: {cfg.get('dropout', '?')}\n")
            f.write(f"- **Label smoothing**: {cfg.get('label_smoothing', '?')}\n")
            f.write(f"- **Class weights**: {'Yes' if cfg.get('class_weights') else 'No'}\n")
            f.write(f"- **Data augmentation**: {'Yes' if cfg.get('augmentation') else 'No'}\n")

            td = r.get("test_development", {})
            f.write(f"\n**Test set accuracy**: {td.get('accuracy', 0)*100:.2f}%\n")
            f.write(f"**Macro F1**: {td.get('macro_f1', 0):.4f}\n\n")

            pc = td.get("per_class", {})
            if pc:
                f.write("| Class | Precision | Recall | F1 | Support |\n")
                f.write("|---|---|---|---|---|\n")
                for cls, m in pc.items():
                    f.write(f"| {cls} | {m['precision']:.4f} | {m['recall']:.4f} | "
                            f"{m['f1']:.4f} | {m['support']} |\n")
                f.write("\n")

        f.write("## Recommendation\n\n")
        if len(rows) > 1:
            best = max(rows[1:], key=lambda r: r["Macro-F1"])
            f.write(f"Best model by Macro-F1: **{best['Model']}** "
                    f"(F1={best['Macro-F1']}, Accuracy={best['Accuracy']}%)\n\n")
        f.write("Before replacing the production model, verify:\n")
        f.write("1. Input preprocessing compatibility with emotion_engine.py\n")
        f.write("2. Four output classes retain correct order [Angry, Happy, Neutral, Sad]\n")
        f.write("3. Inference latency is acceptable for real-time webcam use\n")
        f.write("4. Flask API continues working end-to-end\n")

    print(f"Markdown report saved: {md_path}")


if __name__ == "__main__":
    main()
