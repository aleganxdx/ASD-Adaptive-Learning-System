"""Behavioural and counterfactual scenario tests (Phase J10)."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from multimodal import engagement_score, estimate_engagement_canonical

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_JSON = os.path.join(PROJECT_ROOT, "model", "experiment_j", "behavioural_scenario_results.json")


def run_scenarios():
    now = 1000.0
    cases = [
        {
            "name": "correct_answers_neutral_expression",
            "kwargs": dict(face_available=True, face_emotion="Neutral", face_confidence=0.9, task_accuracy=90, interaction_score=100, now_ts=now),
            "legacy": dict(face_emotion="Neutral", face_confidence=0.9, task_accuracy=90, interaction_score=100),
            "check": lambda r: r["available"] and r["engagement_score"] >= 0.70,
        },
        {
            "name": "correct_answers_looking_away",
            "kwargs": dict(face_available=True, face_emotion="Neutral", face_confidence=0.9, gaze_score=0, gaze_confidence=0.9, task_accuracy=90, interaction_score=100, now_ts=now),
            "legacy": dict(face_emotion="Neutral", face_confidence=0.9, gaze_score=0, gaze_confidence=0.9, task_accuracy=90, interaction_score=100),
            "check": lambda r: r["available"] and r["engagement_score"] >= 0.70,
        },
        {
            "name": "incorrect_answers_happy_expression",
            "kwargs": dict(face_available=True, face_emotion="Happy", face_confidence=0.95, task_accuracy=10, interaction_score=100, now_ts=now),
            "legacy": dict(face_emotion="Happy", face_confidence=0.95, task_accuracy=10, interaction_score=100),
            "check": lambda r: r["available"] and r["engagement_score"] <= 0.60,
        },
        {
            "name": "slow_but_correct_answers",
            "kwargs": dict(task_accuracy=100, response_time_score_val=30, interaction_score=100, now_ts=now),
            "legacy": dict(task_accuracy=100, response_time_score=30, interaction_score=100),
            "check": lambda r: r["available"] and r["engagement_score"] >= 0.90,
        },
        {
            "name": "fast_incorrect_answers",
            "kwargs": dict(task_accuracy=0, response_time_score_val=100, interaction_score=100, now_ts=now),
            "legacy": dict(task_accuracy=0, response_time_score=100, interaction_score=100),
            "check": lambda r: r["available"] and r["engagement_score"] < 0.50,
        },
        {
            "name": "no_visible_face_with_interaction",
            "kwargs": dict(face_available=False, task_accuracy=80, interaction_score=100, now_ts=now),
            "legacy": dict(task_accuracy=80, interaction_score=100),
            "check": lambda r: r["available"] and "task_performance" in r["observed_signals"] and r["engagement_score"] >= 0.75,
        },
        {
            "name": "silent_student_completing_tasks",
            "kwargs": dict(face_available=True, face_emotion="Neutral", face_confidence=0.8, voice_available=False, task_accuracy=85, interaction_score=100, now_ts=now),
            "legacy": dict(face_emotion="Neutral", face_confidence=0.8, task_accuracy=85, interaction_score=100),
            "check": lambda r: r["available"] and "voice_participation" in r["missing_signals"] and r["engagement_score"] >= 0.75,
        },
        {
            "name": "sad_expression_sustained_participation",
            "kwargs": dict(face_available=True, face_emotion="Sad", face_confidence=0.9, task_accuracy=80, interaction_score=100, now_ts=now),
            "legacy": dict(face_emotion="Sad", face_confidence=0.9, task_accuracy=80, interaction_score=100),
            "check": lambda r: r["available"] and r["engagement_score"] >= 0.75,
        },
        {
            "name": "angry_expression_correct_answers",
            "kwargs": dict(face_available=True, face_emotion="Angry", face_confidence=0.9, task_accuracy=90, interaction_score=100, now_ts=now),
            "legacy": dict(face_emotion="Angry", face_confidence=0.9, task_accuracy=90, interaction_score=100),
            "check": lambda r: r["available"] and r["engagement_score"] >= 0.75,
        },
        {
            "name": "temporary_inactivity_all_unavailable",
            "kwargs": dict(now_ts=now),
            "legacy": dict(),
            "check": lambda r: (not r["available"]) and r["engagement_level"] == "Unknown" and r["engagement_score"] is None,
        },
        {
            "name": "stale_emotional_predictions",
            "kwargs": dict(face_available=True, face_emotion="Angry", face_confidence=0.95, face_timestamp=now - 120.0, voice_available=True, voice_emotion="Sad", voice_confidence=0.95, voice_timestamp=now - 120.0, task_accuracy=80, interaction_score=100, now_ts=now),
            "legacy": dict(face_emotion="Angry", face_confidence=0.95, voice_emotion="Sad", voice_confidence=0.95, task_accuracy=80, interaction_score=100),
            "check": lambda r: r["available"] and "visual_behaviour" in r["missing_signals"] and "voice_participation" in r["missing_signals"],
        },
        {
            "name": "conflicting_face_happy_voice_angry",
            "kwargs": dict(face_available=True, face_emotion="Happy", face_confidence=0.85, voice_available=True, voice_emotion="Angry", voice_confidence=0.85, task_accuracy=80, interaction_score=100, now_ts=now),
            "legacy": dict(face_emotion="Happy", face_confidence=0.85, voice_emotion="Angry", voice_confidence=0.85, task_accuracy=80, interaction_score=100),
            "check": lambda r: r["available"] and r["engagement_score"] >= 0.70,
        },
        {
            "name": "invalid_or_missing_response_timing",
            "kwargs": dict(task_accuracy=80, response_time_score_val=float("nan"), interaction_score=100, now_ts=now),
            "legacy": dict(task_accuracy=80, response_time_score=None, interaction_score=100),
            "check": lambda r: r["available"] and r["confidence"] is None,
        },
    ]

    results = []
    passed = 0
    for c in cases:
        canon = estimate_engagement_canonical(**c["kwargs"])
        leg_score, leg_feats = engagement_score(**c["legacy"])
        ok = bool(c["check"](canon))
        if ok:
            passed += 1
        results.append({
            "scenario": c["name"],
            "invariant_passed": ok,
            "legacy_score": leg_score,
            "legacy_features": leg_feats,
            "canonical": canon,
        })

    # Counterfactual check: Happy vs Neutral vs Sad vs Angry identical task performance
    cf_scores = {}
    for emo in ("Happy", "Neutral", "Sad", "Angry"):
        cf_scores[emo] = {
            "legacy": engagement_score(face_emotion=emo, face_confidence=0.9, task_accuracy=80, interaction_score=100)[0],
            "canonical": estimate_engagement_canonical(face_available=True, face_emotion=emo, face_confidence=0.9, task_accuracy=80, interaction_score=100, now_ts=now)["engagement_score"],
        }

    summary = {"total_scenarios": len(results), "passed": passed, "counterfactual_emotion_sensitivity": cf_scores, "scenarios": results}
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Behavioural scenarios: {passed}/{len(results)} passed")
    print("Counterfactual sensitivity:", json.dumps(cf_scores, indent=2))


if __name__ == "__main__":
    run_scenarios()
