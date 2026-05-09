"""
144_Hz Copilot -- Model Precision Evaluator V2
Re-evaluates trained models on the test split and prints detailed precision metrics.
"""

import os, sys, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score,
)
import joblib

sys.path.insert(0, os.path.dirname(__file__))
from services.feature_eng import extract_features_df, FEATURE_NAMES
from config import DATASET_PATH, ISO_MODEL_PATH, XGB_MODEL_PATH, METRICS_PATH
from services.scorer import normalize_iso_score
from config import WEIGHT_ISO, WEIGHT_XGB, THRESHOLD_ALLOW, THRESHOLD_ALERT


def evaluate():
    print("=" * 65)
    print("  144_Hz Copilot -- Precision Evaluation Report V2")
    print("=" * 65)

    # Load data
    print("\n[1] Loading dataset & models...")
    df = pd.read_csv(DATASET_PATH)
    iso = joblib.load(ISO_MODEL_PATH)
    xgb = joblib.load(XGB_MODEL_PATH)

    X = extract_features_df(df)
    y = df["is_fraud"].values

    # Same split as training
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Test set: {len(X_test):,} samples ({y_test.sum()} fraud, {len(y_test)-y_test.sum()} legit)")

    # --- XGBoost Standalone ---
    print("\n" + "-" * 65)
    print("  [A] XGBoost Standalone Metrics")
    print("-" * 65)
    y_pred_xgb = xgb.predict(X_test)
    y_prob_xgb = xgb.predict_proba(X_test)[:, 1]

    precision_xgb = precision_score(y_test, y_pred_xgb)
    recall_xgb = recall_score(y_test, y_pred_xgb)
    f1_xgb = f1_score(y_test, y_pred_xgb)
    auc_xgb = roc_auc_score(y_test, y_prob_xgb)
    ap_xgb = average_precision_score(y_test, y_prob_xgb)
    cm_xgb = confusion_matrix(y_test, y_pred_xgb)

    print(f"\n    Precision        : {precision_xgb*100:.2f}%")
    print(f"    Recall           : {recall_xgb*100:.2f}%")
    print(f"    F1 Score         : {f1_xgb*100:.2f}%")
    print(f"    AUC-ROC          : {auc_xgb:.4f}")
    print(f"    Avg Precision (AP): {ap_xgb:.4f}")
    print(f"\n    Confusion Matrix:")
    print(f"      TN={cm_xgb[0][0]:>6,}   FP={cm_xgb[0][1]:>4,}")
    print(f"      FN={cm_xgb[1][0]:>6,}   TP={cm_xgb[1][1]:>4,}")
    print(f"\n    Classification Report:")
    print(classification_report(y_test, y_pred_xgb, target_names=["Legit", "Fraud"], digits=4))

    # --- IsolationForest Standalone ---
    print("-" * 65)
    print("  [B] IsolationForest Standalone Metrics")
    print("-" * 65)
    iso_raw = iso.decision_function(X_test)
    iso_scores = np.array([normalize_iso_score(s) for s in iso_raw])
    y_pred_iso = (iso_scores >= 0.5).astype(int)

    precision_iso = precision_score(y_test, y_pred_iso, zero_division=0)
    recall_iso = recall_score(y_test, y_pred_iso, zero_division=0)
    f1_iso = f1_score(y_test, y_pred_iso, zero_division=0)
    cm_iso = confusion_matrix(y_test, y_pred_iso)

    print(f"\n    Precision        : {precision_iso*100:.2f}%")
    print(f"    Recall           : {recall_iso*100:.2f}%")
    print(f"    F1 Score         : {f1_iso*100:.2f}%")
    print(f"\n    Confusion Matrix:")
    print(f"      TN={cm_iso[0][0]:>6,}   FP={cm_iso[0][1]:>4,}")
    print(f"      FN={cm_iso[1][0]:>6,}   TP={cm_iso[1][1]:>4,}")

    # --- Ensemble (weighted combination) ---
    print("\n" + "-" * 65)
    print("  [C] Ensemble Metrics (ISO*0.3 + XGB*0.5)")
    print("-" * 65)

    weight_total = WEIGHT_ISO + WEIGHT_XGB
    ensemble_scores = (WEIGHT_ISO / weight_total) * iso_scores + (WEIGHT_XGB / weight_total) * y_prob_xgb

    y_pred_ensemble = np.where(
        ensemble_scores >= THRESHOLD_ALERT, 1,
        np.where(ensemble_scores >= THRESHOLD_ALLOW, 1, 0)
    )

    precision_ens = precision_score(y_test, y_pred_ensemble, zero_division=0)
    recall_ens = recall_score(y_test, y_pred_ensemble, zero_division=0)
    f1_ens = f1_score(y_test, y_pred_ensemble, zero_division=0)
    cm_ens = confusion_matrix(y_test, y_pred_ensemble)

    print(f"\n    Thresholds: ALLOW < {THRESHOLD_ALLOW} | ALERT < {THRESHOLD_ALERT} | BLOCK >= {THRESHOLD_ALERT}")
    print(f"    Precision        : {precision_ens*100:.2f}%")
    print(f"    Recall           : {recall_ens*100:.2f}%")
    print(f"    F1 Score         : {f1_ens*100:.2f}%")
    print(f"\n    Confusion Matrix:")
    print(f"      TN={cm_ens[0][0]:>6,}   FP={cm_ens[0][1]:>4,}")
    print(f"      FN={cm_ens[1][0]:>6,}   TP={cm_ens[1][1]:>4,}")
    print(f"\n    Classification Report:")
    print(classification_report(y_test, y_pred_ensemble, target_names=["Legit", "Fraud"], digits=4))

    # --- Precision at various thresholds ---
    print("-" * 65)
    print("  [D] XGBoost Precision @ Various Thresholds")
    print("-" * 65)
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    print(f"\n    {'Threshold':>10}  {'Precision':>10}  {'Recall':>10}  {'F1':>10}  {'Flagged':>10}")
    print(f"    {'----------':>10}  {'----------':>10}  {'----------':>10}  {'----------':>10}  {'----------':>10}")
    for t in thresholds:
        preds = (y_prob_xgb >= t).astype(int)
        p = precision_score(y_test, preds, zero_division=0)
        r = recall_score(y_test, preds, zero_division=0)
        f = f1_score(y_test, preds, zero_division=0)
        flagged = preds.sum()
        print(f"    {t:>10.1f}  {p*100:>9.2f}%  {r*100:>9.2f}%  {f*100:>9.2f}%  {flagged:>10,}")

    # --- Feature Importance ---
    print("\n" + "-" * 65)
    print("  [E] Feature Importance (V2 Multi-Signal)")
    print("-" * 65)
    importance = dict(zip(FEATURE_NAMES, xgb.feature_importances_.tolist()))
    importance_sorted = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    print()
    for feat, imp in importance_sorted:
        bar = "#" * int(imp * 40)
        print(f"    {feat:25s}  {imp:.4f}  {bar}")

    # V2: Multi-signal analysis
    contributing_5 = sum(1 for v in importance.values() if v > 0.05)
    contributing_3 = sum(1 for v in importance.values() if v > 0.03)
    top_imp = max(importance.values())
    top_name = max(importance, key=importance.get)
    
    print(f"\n    Features > 5% importance: {contributing_5}/{len(FEATURE_NAMES)}")
    print(f"    Features > 3% importance: {contributing_3}/{len(FEATURE_NAMES)}")
    print(f"    Top feature dominance:     {top_name} = {top_imp*100:.1f}%")

    # --- Summary ---
    print("\n" + "=" * 65)
    print("  SUMMARY")
    print("=" * 65)
    print(f"""
    XGBoost Precision    : {precision_xgb*100:.2f}%
    XGBoost Recall       : {recall_xgb*100:.2f}%
    XGBoost F1           : {f1_xgb*100:.2f}%
    XGBoost AUC-ROC      : {auc_xgb:.4f}
    
    Ensemble Precision   : {precision_ens*100:.2f}%
    Ensemble Recall      : {recall_ens*100:.2f}%
    Ensemble F1          : {f1_ens*100:.2f}%
    
    IsolationForest Prec : {precision_iso*100:.2f}%
    IsolationForest Recall: {recall_iso*100:.2f}%
    
    False Positives (XGB): {cm_xgb[0][1]}  (legit txns wrongly flagged)
    False Negatives (XGB): {cm_xgb[1][0]}  (fraud txns missed)
    
    Multi-Signal Score   : {contributing_5} features > 5% (was 1 in V1)
    Top Feature Dominance: {top_imp*100:.1f}% (was 93.7% in V1)
    """)
    print("=" * 65)


if __name__ == "__main__":
    evaluate()
