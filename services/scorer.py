"""
144_Hz Copilot — Ensemble Scorer
Combines Rule Engine + IsolationForest + XGBoost with latency tracking.

Uses ONNX Runtime for ML inference — 4-5x faster than native sklearn.
"""

import time
import numpy as np
from models.rule_engine import rule_engine
from services.feature_eng import extract_features
from config import WEIGHT_ISO, WEIGHT_XGB, WEIGHT_RULE, THRESHOLD_ALLOW, THRESHOLD_ALERT


def normalize_iso_score(raw_score: float, offset: float = -0.1, scale: float = 0.2) -> float:
    """Normalize IsolationForest decision_function output to 0-1 (higher = more anomalous)."""
    score = 1.0 / (1.0 + np.exp(-(-(raw_score - offset) / max(scale, 1e-6))))
    return float(np.clip(score, 0.0, 1.0))


def score_transaction(txn: dict, iso_model, xgb_model) -> dict:
    """
    Score a transaction through the 3-layer ensemble.

    iso_model / xgb_model can be:
      - ONNX InferenceSession objects (fast path)
      - sklearn/xgboost model objects (fallback)
    """
    latency = {}

    # ── Layer 1: Rule Engine ───────────────────────────────
    t0 = time.perf_counter()
    rule_score = rule_engine(txn)
    latency["rule_engine_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    # If rule matched with high confidence, short-circuit
    if rule_score is not None and rule_score >= 0.9:
        decision = "BLOCK"
        return {
            "risk_score": round(rule_score, 4),
            "decision": decision,
            "components": {
                "rule_engine": round(rule_score, 4),
                "isolation_forest": None,
                "xgboost": None,
            },
            "latency": latency,
            "short_circuit": True,
        }

    # ── Feature extraction ─────────────────────────────────
    t_feat = time.perf_counter()
    features = extract_features(txn)
    features_2d = features.reshape(1, -1).astype(np.float32)
    latency["feature_eng_ms"] = round((time.perf_counter() - t_feat) * 1000, 2)

    # ── Layer 2: IsolationForest ───────────────────────────
    t0 = time.perf_counter()
    if hasattr(iso_model, 'run'):
        # ONNX Runtime path
        input_name = iso_model.get_inputs()[0].name
        outputs = iso_model.run(None, {input_name: features_2d})
        # ONNX IsolationForest: outputs[1] is shape (1,1) — decision_function score
        iso_raw = float(outputs[1][0][0])
    else:
        # sklearn fallback
        iso_raw = iso_model.decision_function(features_2d)[0]
    iso_score = normalize_iso_score(iso_raw)
    latency["isolation_forest_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    # ── Layer 3: XGBoost ───────────────────────────────────
    t0 = time.perf_counter()
    if hasattr(xgb_model, 'run'):
        # ONNX Runtime path
        input_name = xgb_model.get_inputs()[0].name
        outputs = xgb_model.run(None, {input_name: features_2d})
        # XGB ONNX: outputs[1] is shape (1,2) — [prob_class0, prob_class1]
        xgb_score = float(outputs[1][0][1])
    else:
        # sklearn fallback
        xgb_score = float(xgb_model.predict_proba(features_2d)[0][1])
    latency["xgboost_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    # ── Weighted Ensemble ──────────────────────────────────
    if rule_score is not None:
        final_score = (
            WEIGHT_RULE * rule_score +
            WEIGHT_ISO * iso_score +
            WEIGHT_XGB * xgb_score
        )
    else:
        # No rule fired — redistribute rule weight
        weight_total = WEIGHT_ISO + WEIGHT_XGB
        final_score = (
            (WEIGHT_ISO / weight_total) * iso_score +
            (WEIGHT_XGB / weight_total) * xgb_score
        )

    final_score = float(np.clip(final_score, 0.0, 1.0))

    # ── Policy Decision ────────────────────────────────────
    if final_score < THRESHOLD_ALLOW:
        decision = "ALLOW"
    elif final_score < THRESHOLD_ALERT:
        decision = "ALERT"
    else:
        decision = "BLOCK"

    latency["total_sync_ms"] = round(
        latency["rule_engine_ms"] + latency.get("feature_eng_ms", 0) +
        latency.get("isolation_forest_ms", 0) + latency.get("xgboost_ms", 0), 2
    )

    return {
        "risk_score": round(final_score, 4),
        "decision": decision,
        "components": {
            "rule_engine": round(rule_score, 4) if rule_score is not None else None,
            "isolation_forest": round(iso_score, 4),
            "xgboost": round(xgb_score, 4),
        },
        "latency": latency,
        "short_circuit": False,
    }
