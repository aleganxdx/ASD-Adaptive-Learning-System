import csv
import json
import os
import random
from collections import Counter

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_CSV = os.path.join(PROJECT_ROOT, "dataset", "knowledge_tracing", "raw", "skill_builder_data_corrected.csv")
MANIFEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "knowledge_tracing", "manifests")
SEED = 20261127


def main():
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    df = pd.read_csv(RAW_CSV, low_memory=False, encoding="latin1")
    raw_rows = len(df)
    excluded = Counter()

    # Keep only valid user_id, problem_id, order_id, skill_id, correct in {0,1}
    df = df.dropna(subset=["user_id", "problem_id", "order_id"])
    excluded["missing_ids"] = raw_rows - len(df)

    before_skill = len(df)
    df = df[df["skill_id"].notna() & (df["skill_id"].astype(str).str.strip() != "") & (df["skill_id"].astype(str) != "NA")]
    excluded["missing_skill_id"] = before_skill - len(df)

    before_corr = len(df)
    df = df[df["correct"].isin([0, 1, 0.0, 1.0])]
    excluded["invalid_correct"] = before_corr - len(df)

    # Deduplicate by order_id so multi-skill rows are not counted twice
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["order_id"], keep="first")
    excluded["duplicate_order_id"] = before_dedup - len(df)

    df["user_id"] = df["user_id"].astype(int).astype(str)
    df["problem_id"] = df["problem_id"].astype(int).astype(str)
    df["order_id"] = df["order_id"].astype(int)
    df["skill_id"] = df["skill_id"].astype(str).str.strip()
    df["correct"] = df["correct"].astype(int)
    if "ms_first_response" in df.columns:
        df["ms_first_response"] = pd.to_numeric(df["ms_first_response"], errors="coerce")

    # Sort chronologically within each student
    df = df.sort_values(["user_id", "order_id"]).reset_index(drop=True)
    df["interaction_order"] = df.groupby("user_id").cumcount() + 1

    # Exclude students with < 2 interactions (cannot form next-step sequential prediction)
    seq_lens = df.groupby("user_id")["order_id"].transform("count")
    before_short = len(df)
    df = df[seq_lens >= 2].reset_index(drop=True)
    excluded["short_student_seq_lt2"] = before_short - len(df)

    # Student-independent 70 / 15 / 15 split
    students = sorted(df["user_id"].unique().tolist())
    rng = random.Random(SEED)
    rng.shuffle(students)
    n_train = int(round(0.70 * len(students)))
    n_val = int(round(0.15 * len(students)))
    train_s = set(students[:n_train])
    val_s = set(students[n_train : n_train + n_val])
    test_s = set(students[n_train + n_val :])

    def assign_split(u):
        if u in train_s:
            return "train"
        if u in val_s:
            return "validation"
        return "test"

    df["split"] = df["user_id"].map(assign_split)
    cols = [
        "user_id", "skill_id", "problem_id", "order_id",
        "interaction_order", "correct", "ms_first_response", "split",
    ]
    df = df[cols]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]

    # Leakage checks
    assert len(set(train_df["user_id"]) & set(val_df["user_id"])) == 0
    assert len(set(train_df["user_id"]) & set(test_df["user_id"])) == 0
    assert len(set(val_df["user_id"]) & set(test_df["user_id"])) == 0
    assert len(set(train_df["order_id"]) & set(val_df["order_id"])) == 0
    assert len(set(train_df["order_id"]) & set(test_df["order_id"])) == 0
    assert len(set(val_df["order_id"]) & set(test_df["order_id"])) == 0

    train_skills = set(train_df["skill_id"])
    val_unseen = set(val_df["skill_id"]) - train_skills
    test_unseen = set(test_df["skill_id"]) - train_skills

    train_df.to_csv(os.path.join(MANIFEST_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(MANIFEST_DIR, "validation.csv"), index=False)
    test_df.to_csv(os.path.join(MANIFEST_DIR, "test.csv"), index=False)

    summary = {
        "source": "ASSISTments 2009-2010 Skill Builder (Corrected CSV)",
        "seed": SEED,
        "raw_rows": raw_rows,
        "retained_rows": len(df),
        "excluded_counts": dict(excluded),
        "total_students": len(students),
        "total_skills": int(df["skill_id"].nunique()),
        "splits": {
            "train": {"rows": len(train_df), "students": int(train_df["user_id"].nunique()), "skills": int(train_df["skill_id"].nunique()), "correct_rate": round(float(train_df["correct"].mean()), 4)},
            "validation": {"rows": len(val_df), "students": int(val_df["user_id"].nunique()), "skills": int(val_df["skill_id"].nunique()), "unseen_skills": len(val_unseen), "correct_rate": round(float(val_df["correct"].mean()), 4)},
            "test": {"rows": len(test_df), "students": int(test_df["user_id"].nunique()), "skills": int(test_df["skill_id"].nunique()), "unseen_skills": len(test_unseen), "correct_rate": round(float(test_df["correct"].mean()), 4)},
        },
        "leakage_checks": {"student_overlap": 0, "order_id_overlap": 0},
    }
    with open(os.path.join(MANIFEST_DIR, "dataset_audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
