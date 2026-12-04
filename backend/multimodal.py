"""Confidence-aware fusion of available affect, gaze, and learning signals.

Scores are heuristic operational indicators, not clinical measurements or a
validated learner engagement model. Missing modalities are omitted and the
remaining feature weights are renormalized.
"""

import math
import time

try:
    from .config import ATTENTION_MAP, EMOTIONS
except ImportError:
    from config import ATTENTION_MAP, EMOTIONS


def canonical_unavailable(model_id="unavailable", reason="unavailable", timestamp=None):
    """Explicit unavailable state (never fabricated Neutral)."""
    return {
        "probabilities": {e: 0.0 for e in EMOTIONS},
        "predicted_emotion": None,
        "confidence": 0.0,
        "available": False,
        "signal_quality": 0.0,
        "timestamp": float(time.time() if timestamp is None else timestamp),
        "model_id": model_id,
        "is_fallback": False,
        "reason": reason,
    }


def _extract_valid_probs(obs, max_age_sec=None, now_ts=None):
    if not isinstance(obs, dict) or not obs.get("available", False) or obs.get("is_fallback", False):
        return None, 0.0, 0.0
    if max_age_sec is not None and obs.get("timestamp") is not None:
        ref_ts = time.time() if now_ts is None else float(now_ts)
        age = ref_ts - float(obs["timestamp"])
        if age > float(max_age_sec) or age < -5.0:
            return None, 0.0, 0.0

    probs_dict = obs.get("probabilities")
    if not isinstance(probs_dict, dict):
        return None, 0.0, 0.0

    vec = []
    for e in EMOTIONS:
        val = probs_dict.get(e, 0.0)
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None, 0.0, 0.0
        if not math.isfinite(fval) or fval < 0.0:
            return None, 0.0, 0.0
        vec.append(fval)

    total = sum(vec)
    if total <= 0.0:
        return None, 0.0, 0.0
    norm = [v / total for v in vec]
    conf = max(norm)
    qual = obs.get("signal_quality", 1.0)
    try:
        qual = max(0.0, min(1.0, float(qual)))
    except (TypeError, ValueError):
        qual = 0.0
    if not math.isfinite(qual):
        qual = 0.0
    return norm, conf, qual


def fuse_canonical_emotions(
    face_obs=None,
    voice_obs=None,
    strategy="quality_reliability",
    static_face_weight=0.5,
    reliability_weights=None,
    max_age_sec=15.0,
    min_confidence=0.0,
    now_ts=None,
):
    """Fuse canonical facial and vocal probability vectors under Experiment I strategies."""
    ref_ts = float(time.time() if now_ts is None else now_ts)
    f_vec, f_conf, f_qual = _extract_valid_probs(face_obs, max_age_sec=max_age_sec, now_ts=ref_ts)
    v_vec, v_conf, v_qual = _extract_valid_probs(voice_obs, max_age_sec=max_age_sec, now_ts=ref_ts)

    if strategy == "facial_only":
        v_vec = None
    elif strategy == "voice_only":
        f_vec = None

    if f_vec is None and v_vec is None:
        return canonical_unavailable(model_id=f"fusion_{strategy}", reason="no_valid_modality", timestamp=ref_ts)

    if f_vec is not None and v_vec is None:
        w_f, w_v = 1.0, 0.0
        fused_vec = list(f_vec)
    elif v_vec is not None and f_vec is None:
        w_f, w_v = 0.0, 1.0
        fused_vec = list(v_vec)
    else:
        rel = reliability_weights or {"face": 1.0, "voice": 1.0}
        r_f = max(0.0, float(rel.get("face", 1.0)))
        r_v = max(0.0, float(rel.get("voice", 1.0)))

        if strategy == "equal_weight":
            w_f, w_v = 0.5, 0.5
        elif strategy == "confidence_weighted":
            w_f, w_v = f_conf, v_conf
        elif strategy == "quality_reliability":
            w_f = r_f * f_qual * f_conf
            w_v = r_v * v_qual * v_conf
        elif strategy == "static_weighted":
            w_f = max(0.0, min(1.0, float(static_face_weight)))
            w_v = 1.0 - w_f
        else:
            raise ValueError(f"Unknown fusion strategy: {strategy}")

        denom = w_f + w_v
        if denom <= 0.0 or not math.isfinite(denom):
            return canonical_unavailable(model_id=f"fusion_{strategy}", reason="zero_fusion_weights", timestamp=ref_ts)

        w_f /= denom
        w_v /= denom
        fused_vec = [w_f * f_vec[i] + w_v * v_vec[i] for i in range(len(EMOTIONS))]

    best_idx = max(range(len(EMOTIONS)), key=lambda i: fused_vec[i])
    best_conf = float(fused_vec[best_idx])
    if best_conf < float(min_confidence):
        return {
            "probabilities": {EMOTIONS[i]: float(fused_vec[i]) for i in range(len(EMOTIONS))},
            "predicted_emotion": None,
            "confidence": best_conf,
            "available": False,
            "signal_quality": max(f_qual if f_vec is not None else 0.0, v_qual if v_vec is not None else 0.0),
            "timestamp": ref_ts,
            "model_id": f"fusion_{strategy}",
            "is_fallback": False,
            "weights": {"face": round(w_f, 4), "voice": round(w_v, 4)},
            "reason": "below_min_confidence",
        }

    return {
        "probabilities": {EMOTIONS[i]: float(fused_vec[i]) for i in range(len(EMOTIONS))},
        "predicted_emotion": EMOTIONS[best_idx],
        "confidence": best_conf,
        "available": True,
        "signal_quality": round(
            (w_f * f_qual if f_vec is not None else 0.0) + (w_v * v_qual if v_vec is not None else 0.0),
            4,
        ),
        "timestamp": ref_ts,
        "model_id": f"fusion_{strategy}",
        "is_fallback": False,
        "weights": {"face": round(w_f, 4), "voice": round(w_v, 4)},
    }


def fuse_emotion(face_emotion=None, face_confidence=0.0,
                 voice_emotion=None, voice_confidence=0.0):
    """Confidence-weight the available face and voice categorical outputs."""
    scores = {}
    for emotion, confidence in ((face_emotion, face_confidence),
                                (voice_emotion, voice_confidence)):
        if emotion in ATTENTION_MAP:
            try:
                weight = max(0.0, min(1.0, float(confidence)))
            except (TypeError, ValueError):
                weight = 0.0
            if weight:
                scores[emotion] = scores.get(emotion, 0.0) + weight
    return max(scores, key=scores.get) if scores else "Neutral"


def engagement_score(*, face_emotion=None, face_confidence=0.0,
                     voice_emotion=None, voice_confidence=0.0,
                     gaze_score=None, gaze_confidence=0.0,
                     task_accuracy=None, response_time_score=None,
                     interaction_score=None):
    """Return (0..100 score, used feature names) from valid observations."""
    features = []

    if face_emotion in ATTENTION_MAP and face_confidence > 0:
        features.append(("face", ATTENTION_MAP[face_emotion], 0.30 * min(1.0, face_confidence)))
    if voice_emotion in ATTENTION_MAP and voice_confidence > 0:
        features.append(("voice", ATTENTION_MAP[voice_emotion], 0.20 * min(1.0, voice_confidence)))
    if gaze_score is not None and gaze_confidence > 0:
        features.append(("gaze", max(0, min(100, gaze_score)), 0.25 * min(1.0, gaze_confidence)))
    if task_accuracy is not None:
        features.append(("task_performance", max(0, min(100, task_accuracy)), 0.15))
    if response_time_score is not None:
        features.append(("response_behavior", max(0, min(100, response_time_score)), 0.05))
    if interaction_score is not None:
        features.append(("interaction", max(0, min(100, interaction_score)), 0.05))

    total_weight = sum(weight for _, _, weight in features)
    if total_weight <= 0:
        return None, []
    score = sum(value * weight for _, value, weight in features) / total_weight
    feature_names = [name for name, _, _ in features]

    if len(feature_names) >= 2:
        try:
            from .engagement_model import predict_learned_engagement
        except ImportError:
            from engagement_model import predict_learned_engagement
        learned = predict_learned_engagement({
            "face_emotion": face_emotion,
            "face_confidence": face_confidence,
            "voice_emotion": voice_emotion,
            "voice_confidence": voice_confidence,
            "gaze_score": gaze_score,
            "gaze_confidence": gaze_confidence,
            "task_accuracy": task_accuracy,
            "response_time_score": response_time_score,
            "interaction_score": interaction_score,
        })
        if learned is not None:
            return learned, ["learned_model", *feature_names]
    return round(score), feature_names


def response_time_score(response_time_ms, estimated_time_s):
    """Coarse interaction pacing score; missing/invalid timings are omitted."""
    try:
        actual = float(response_time_ms) / 1000.0
        expected = float(estimated_time_s)
    except (TypeError, ValueError):
        return None
    if actual <= 0 or expected <= 0:
        return None
    ratio = actual / expected
    return round(max(0, min(100, 100 - abs(ratio - 1.0) * 30)))


def _valid_unit_float(val):
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return max(0.0, min(1.0, f))


def _valid_pct_float(val):
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return max(0.0, min(100.0, f))


def estimate_engagement_canonical(
    *,
    face_available=False,
    face_emotion=None,
    face_confidence=0.0,
    face_timestamp=None,
    voice_available=False,
    voice_emotion=None,
    voice_confidence=0.0,
    voice_timestamp=None,
    gaze_score=None,
    gaze_confidence=0.0,
    gaze_timestamp=None,
    task_accuracy=None,
    response_time_score_val=None,
    interaction_score=None,
    interaction_timestamp=None,
    max_age_sec=30.0,
    min_coverage=0.15,
    now_ts=None,
):
    """Non-penalizing, uncertainty-aware operational engagement estimate (Phase J11).

    Distinguishes observable task-oriented involvement from emotional expression
    and missing observations. Does NOT penalize Neutral/Sad/Angry expressions,
    averted gaze, silence, or slow responses.
    """
    ref_ts = float(time.time() if now_ts is None else now_ts)

    def _is_fresh(ts):
        if ts is None:
            return True
        try:
            age = ref_ts - float(ts)
            return -5.0 <= age <= float(max_age_sec)
        except (TypeError, ValueError):
            return False

    observed_signals = []
    missing_signals = []
    weighted_terms = []

    # 1. Task accuracy (strongest objective task-involvement signal)
    acc_v = _valid_pct_float(task_accuracy)
    if acc_v is not None:
        observed_signals.append("task_performance")
        weighted_terms.append((acc_v / 100.0, 0.35))
    else:
        missing_signals.append("task_performance")

    # 2. Active interaction / participation (non-zero when interacting)
    inter_v = _valid_pct_float(interaction_score)
    if inter_v is not None and _is_fresh(interaction_timestamp):
        observed_signals.append("interaction")
        weighted_terms.append((inter_v / 100.0, 0.30))
    else:
        missing_signals.append("interaction")

    # 3. Facial presence (visibility only, never penalizing Neutral/Sad/Angry)
    f_conf = _valid_unit_float(face_confidence)
    if face_available and f_conf is not None and f_conf > 0.0 and _is_fresh(face_timestamp):
        observed_signals.append("visual_behaviour")
        weighted_terms.append((0.70, 0.15 * f_conf))
    else:
        missing_signals.append("visual_behaviour")

    # 4. Vocal presence (speech participation only, silence is missing not negative)
    v_conf = _valid_unit_float(voice_confidence)
    if voice_available and v_conf is not None and v_conf > 0.0 and _is_fresh(voice_timestamp):
        observed_signals.append("voice_participation")
        weighted_terms.append((0.70, 0.10 * v_conf))
    else:
        missing_signals.append("voice_participation")

    # 5. Coarse gaze availability (only when MediaPipe returns valid landmarks; never penalizes averted gaze harshly)
    g_val = _valid_pct_float(gaze_score)
    g_conf = _valid_unit_float(gaze_confidence)
    if g_val is not None and g_conf is not None and g_conf > 0.0 and _is_fresh(gaze_timestamp):
        observed_signals.append("gaze_proxy")
        # Floor at 0.50 so looking away never triggers automatic disengagement
        gaze_norm = 0.50 + 0.50 * (g_val / 100.0)
        weighted_terms.append((gaze_norm, 0.10 * g_conf))
    else:
        missing_signals.append("gaze_proxy")

    # Note: response_time_score_val and facial/vocal emotion categories are tracked as
    # context only and never penalize slow responders or atypical emotional expressions.
    total_possible_weight = 1.0
    total_obs_weight = sum(w for _, w in weighted_terms)
    evidence_coverage = round(max(0.0, min(1.0, total_obs_weight / total_possible_weight)), 4)

    if total_obs_weight <= 0.0 or evidence_coverage < float(min_coverage):
        return {
            "engagement_score": None,
            "engagement_level": "Unknown",
            "available": False,
            "evidence_coverage": evidence_coverage,
            "confidence": None,
            "source": "experimental_non_penalizing",
            "observed_signals": observed_signals,
            "missing_signals": missing_signals,
            "timestamp": ref_ts,
        }

    score_01 = sum(val * w for val, w in weighted_terms) / total_obs_weight
    score_01 = round(max(0.0, min(1.0, score_01)), 4)
    if score_01 >= 0.75:
        level = "Very High"
    elif score_01 >= 0.50:
        level = "High"
    elif score_01 >= 0.25:
        level = "Low"
    else:
        level = "Very Low"

    return {
        "engagement_score": score_01,
        "engagement_level": level,
        "available": True,
        "evidence_coverage": evidence_coverage,
        "confidence": None,
        "source": "experimental_non_penalizing",
        "observed_signals": observed_signals,
        "missing_signals": missing_signals,
        "timestamp": ref_ts,
    }


class EngagementTemporalSmoother:
    """Per-session temporal smoother for engagement scores (Phase J12)."""

    def __init__(self, method="ema", alpha=0.35, window_size=5):
        self.method = method
        self.alpha = float(alpha)
        self.window_size = int(window_size)
        self._sessions = {}

    def reset(self, session_id="default"):
        self._sessions.pop(session_id, None)

    def update(self, score, session_id="default"):
        if score is None:
            return None
        try:
            val = float(score)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None

        hist = self._sessions.setdefault(session_id, [])
        if self.method == "ema":
            prev = hist[-1] if hist else val
            smoothed = self.alpha * val + (1.0 - self.alpha) * prev
            hist.append(smoothed)
            if len(hist) > self.window_size:
                hist.pop(0)
            return round(smoothed, 4)

        hist.append(val)
        if len(hist) > self.window_size:
            hist.pop(0)
        if self.method == "rolling_median":
            s = sorted(hist)
            mid = len(s) // 2
            med = s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])
            return round(med, 4)
        return round(sum(hist) / len(hist), 4)
