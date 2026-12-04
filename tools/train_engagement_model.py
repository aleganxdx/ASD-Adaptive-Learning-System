"""Train/evaluate a participant-separated engagement classifier.

Input labels must come from an approved, consented data collection and human
coding. The script has no synthetic-data or heuristic-label mode.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.engagement_model import FEATURE_NAMES, encode_features


REQUIRED_COLUMNS = {
    "participant_id", "engagement_label", "face_emotion", "face_confidence",
    "voice_emotion", "voice_confidence", "gaze_score", "gaze_confidence",
    "task_accuracy", "response_time_score", "interaction_score",
}


def load_rows(path):
    rows, labels, groups = [], [], []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
        for line_number, row in enumerate(reader, start=2):
            participant = (row.get("participant_id") or "").strip()
            label = (row.get("engagement_label") or "").strip().lower()
            if not participant:
                raise ValueError(f"Row {line_number}: participant_id is required")
            if label not in ("engaged", "disengaged", "1", "0"):
                raise ValueError(f"Row {line_number}: label must be engaged/disengaged or 1/0")
            row["face_emotion"] = (row.get("face_emotion") or "").strip().capitalize()
            row["voice_emotion"] = (row.get("voice_emotion") or "").strip().capitalize()
            rows.append(encode_features(row))
            labels.append(1 if label in ("engaged", "1") else 0)
            groups.append(participant)
    if not rows:
        raise ValueError("CSV contains no labeled observations")
    return np.vstack(rows), np.asarray(labels), np.asarray(groups)


def train_and_evaluate(csv_path, artifact_path, report_path):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 classification_report, confusion_matrix,
                                 f1_score, precision_score, recall_score,
                                 roc_auc_score)
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    import joblib

    x, y, groups = load_rows(csv_path)
    participant_count = len(set(groups))
    if participant_count < 5:
        raise ValueError("At least 5 distinct participants are required for grouped 5-fold evaluation")
    if len(set(y)) != 2:
        raise ValueError("Both engaged and disengaged labels are required")

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261025)
    # Verify each held-out fold has both classes; if not, dataset balance by
    # participant is insufficient for a meaningful binary evaluation.
    splits = list(splitter.split(x, y, groups))
    for fold, (_, test_index) in enumerate(splits, start=1):
        if len(set(y[test_index])) != 2:
            raise ValueError(
                f"Fold {fold} has one label only. Collect/balance labeled observations across participants."
            )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=20261025,
            n_jobs=-1,
        )),
    ])
    predictions = cross_val_predict(pipeline, x, y, groups=groups, cv=splits, method="predict")
    probabilities = cross_val_predict(pipeline, x, y, groups=groups, cv=splits,
                                      method="predict_proba")[:, 1]
    metrics = {
        "evaluation": "5-fold StratifiedGroupKFold; participant groups kept separate",
        "observations": int(len(y)),
        "participants": int(participant_count),
        "class_counts": {"disengaged": int((y == 0).sum()), "engaged": int((y == 1).sum())},
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "precision_engaged": float(precision_score(y, predictions, zero_division=0)),
        "recall_engaged": float(recall_score(y, predictions, zero_division=0)),
        "f1_engaged": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "confusion_matrix_labels_disengaged_engaged": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y, predictions, labels=[0, 1], target_names=["disengaged", "engaged"],
            zero_division=0, output_dict=True,
        ),
    }

    # Fit final deployable artifact only after cross-validation is computed.
    pipeline.fit(x, y)
    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "feature_names": list(FEATURE_NAMES)}, artifact_path)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Approved human-labeled observation CSV")
    parser.add_argument("--artifact", type=Path, default=ROOT / "model" / "engagement_model.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "eval_reports" / "engagement_model_metrics.json")
    args = parser.parse_args()
    try:
        metrics = train_and_evaluate(args.csv, args.artifact, args.report)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(metrics, indent=2))
    print(f"Model saved to: {args.artifact}")
    print(f"Participant-separated metrics saved to: {args.report}")


if __name__ == "__main__":
    main()
