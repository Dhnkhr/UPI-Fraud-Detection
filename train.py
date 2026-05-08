"""
144_Hz Copilot — ML Training Pipeline
Trains IsolationForest + XGBoost, handles class imbalance with SMOTE,
saves models and evaluation metrics.
"""

import os, sys, json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import joblib

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))
from services.feature_eng import extract_features_df, FEATURE_NAMES
from config import DATASET_PATH, ISO_MODEL_PATH, XGB_MODEL_PATH, METRICS_PATH, MODEL_DIR


def train():
    print("=" * 60)
    print("  144_Hz Copilot — ML Training Pipeline")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────────
    print("\n[1/6] Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    print(f"      {len(df):,} transactions | {df['is_fraud'].sum()} fraud ({df['is_fraud'].mean()*100:.1f}%)")

    # ── Feature extraction ─────────────────────────────────
    print("[2/6] Extracting features...")
    X = extract_features_df(df)
    y = df["is_fraud"].values
    print(f"      Feature shape: {X.shape} | Features: {FEATURE_NAMES}")

    # ── Train/test split ───────────────────────────────────
    print("[3/6] Splitting train/test (80/20, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train):,} | Test: {len(X_test):,}")

    # ── SMOTE ──────────────────────────────────────────────
    print("[4/6] Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"      Before SMOTE: {len(X_train):,} | After: {len(X_train_res):,}")
    print(f"      Fraud ratio after SMOTE: {y_train_res.mean()*100:.1f}%")

    # ── Train IsolationForest ──────────────────────────────
    print("[5/6] Training models...")
    print("      [5a] IsolationForest (unsupervised, contamination=0.02)...")
    t0 = time.perf_counter()
    iso = IsolationForest(
        contamination=0.02,
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train_res)
    iso_time = time.perf_counter() - t0
    print(f"           Trained in {iso_time:.1f}s")

    # ── Train XGBoost ──────────────────────────────────────
    print("      [5b] XGBoost (supervised, max_depth=4)...")
    t0 = time.perf_counter()
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        scale_pos_weight=49,
        tree_method="hist",
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
    )
    xgb.fit(X_train_res, y_train_res)
    xgb_time = time.perf_counter() - t0
    print(f"           Trained in {xgb_time:.1f}s")

    # ── Save models ────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(iso, ISO_MODEL_PATH)
    joblib.dump(xgb, XGB_MODEL_PATH)
    print(f"      Models saved to {MODEL_DIR}")

    # ── Evaluate ───────────────────────────────────────────
    print("\n[6/6] Evaluating on test set...")

    # XGBoost predictions
    y_pred_xgb = xgb.predict(X_test)
    y_prob_xgb = xgb.predict_proba(X_test)[:, 1]

    # IsolationForest anomaly scores
    iso_raw = iso.decision_function(X_test)
    iso_scores = 1 - (iso_raw - iso_raw.min()) / (iso_raw.max() - iso_raw.min())

    # Ensemble score
    ensemble_scores = 0.5 * y_prob_xgb + 0.3 * iso_scores
    y_pred_ensemble = (ensemble_scores >= 0.45).astype(int)

    # Metrics
    precision = precision_score(y_test, y_pred_xgb)
    recall    = recall_score(y_test, y_pred_xgb)
    f1        = f1_score(y_test, y_pred_xgb)
    auc       = roc_auc_score(y_test, y_prob_xgb)
    cm        = confusion_matrix(y_test, y_pred_xgb)

    print(f"\n      --- XGBoost Metrics ---")
    print(f"      Precision : {precision*100:.1f}%")
    print(f"      Recall    : {recall*100:.1f}%")
    print(f"      F1 Score  : {f1*100:.1f}%")
    print(f"      AUC-ROC   : {auc:.4f}")
    print(f"\n      Confusion Matrix:")
    print(f"      TN={cm[0][0]:,}  FP={cm[0][1]:,}")
    print(f"      FN={cm[1][0]:,}  TP={cm[1][1]:,}")

    # Feature importance
    importance = dict(zip(FEATURE_NAMES, xgb.feature_importances_.tolist()))
    importance_sorted = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    print(f"\n      Feature Importance:")
    for feat, imp in importance_sorted.items():
        bar = "#" * int(imp * 50)
        print(f"      {feat:25s} {imp:.3f}  {bar}")

    # ── Save metrics ───────────────────────────────────────
    metrics = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "auc_roc": round(auc, 4),
        "confusion_matrix": {
            "tn": int(cm[0][0]),
            "fp": int(cm[0][1]),
            "fn": int(cm[1][0]),
            "tp": int(cm[1][1]),
        },
        "feature_importance": importance_sorted,
        "training_samples": len(X_train_res),
        "test_samples": len(X_test),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n      Metrics saved to {METRICS_PATH}")

    # ── Latency benchmark ─────────────────────────────────
    print("\n      --- Inference Latency Benchmark (100 runs) ---")
    dummy = X_test[0:1]

    # Warmup
    iso.decision_function(dummy)
    xgb.predict_proba(dummy)

    iso_times = []
    xgb_times = []
    for _ in range(100):
        t = time.perf_counter()
        iso.decision_function(dummy)
        iso_times.append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        xgb.predict_proba(dummy)
        xgb_times.append((time.perf_counter() - t) * 1000)

    print(f"      IsolationForest: median={np.median(iso_times):.2f}ms  p95={np.percentile(iso_times, 95):.2f}ms")
    print(f"      XGBoost:         median={np.median(xgb_times):.2f}ms  p95={np.percentile(xgb_times, 95):.2f}ms")
    print(f"      Total ML:        median={np.median(np.array(iso_times)+np.array(xgb_times)):.2f}ms")

    print("\n" + "=" * 60)
    print("  Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    train()
