"""
144_Hz Copilot — Convert sklearn/XGBoost models to ONNX Runtime format.
ONNX inference is 5-10x faster for single-sample predictions.
"""

import os
import sys
import time
import numpy as np
import joblib
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(__file__))
from config import ISO_MODEL_PATH, XGB_MODEL_PATH, MODEL_DIR

ONNX_ISO_PATH = os.path.join(MODEL_DIR, "iso_forest.onnx")
ONNX_XGB_PATH = os.path.join(MODEL_DIR, "xgb_model.onnx")
N_FEATURES = 16  # V3: 16 features


def convert_isolation_forest():
    """Convert IsolationForest .pkl -> .onnx"""
    from skl2onnx import to_onnx

    print("[convert] Loading IsolationForest from pkl...")
    iso = joblib.load(ISO_MODEL_PATH)

    # Fix: ensure max_features matches actual feature count
    iso.max_features_ = N_FEATURES

    print("[convert] Converting to ONNX...")
    dummy = np.zeros((1, N_FEATURES), dtype=np.float32)
    onnx_model = to_onnx(iso, dummy, target_opset={"": 15, "ai.onnx.ml": 3})

    with open(ONNX_ISO_PATH, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"[convert] Saved: {ONNX_ISO_PATH}")
    return ONNX_ISO_PATH


def convert_xgboost():
    """Convert XGBClassifier .pkl → .onnx"""
    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType

    print("[convert] Loading XGBoost from pkl...")
    xgb = joblib.load(XGB_MODEL_PATH)

    print("[convert] Converting to ONNX...")
    initial_type = [("features", FloatTensorType([None, N_FEATURES]))]
    onnx_model = convert_xgboost(xgb, initial_types=initial_type, target_opset=15)

    with open(ONNX_XGB_PATH, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"[convert] Saved: {ONNX_XGB_PATH}")
    return ONNX_XGB_PATH


def benchmark():
    """Compare sklearn vs ONNX Runtime inference latency."""
    print("\n[benchmark] Running latency comparison (200 iterations)...")

    dummy = np.zeros((1, N_FEATURES), dtype=np.float32)

    # --- sklearn ---
    iso_sk = joblib.load(ISO_MODEL_PATH)
    xgb_sk = joblib.load(XGB_MODEL_PATH)
    # warmup
    for _ in range(10):
        iso_sk.decision_function(dummy)
        xgb_sk.predict_proba(dummy)

    sk_times = []
    for _ in range(200):
        t = time.perf_counter()
        iso_sk.decision_function(dummy)
        xgb_sk.predict_proba(dummy)
        sk_times.append((time.perf_counter() - t) * 1000)

    # --- ONNX Runtime ---
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    iso_sess = ort.InferenceSession(ONNX_ISO_PATH, opts)
    xgb_sess = ort.InferenceSession(ONNX_XGB_PATH, opts)

    iso_input_name = iso_sess.get_inputs()[0].name
    xgb_input_name = xgb_sess.get_inputs()[0].name
    # warmup
    for _ in range(10):
        iso_sess.run(None, {iso_input_name: dummy})
        xgb_sess.run(None, {xgb_input_name: dummy})

    ort_times = []
    for _ in range(200):
        t = time.perf_counter()
        iso_sess.run(None, {iso_input_name: dummy})
        xgb_sess.run(None, {xgb_input_name: dummy})
        ort_times.append((time.perf_counter() - t) * 1000)

    sk_med = np.median(sk_times)
    ort_med = np.median(ort_times)
    speedup = sk_med / ort_med

    print(f"\n      sklearn:     median={sk_med:.2f}ms  p95={np.percentile(sk_times, 95):.2f}ms")
    print(f"      ONNX Runtime: median={ort_med:.2f}ms  p95={np.percentile(ort_times, 95):.2f}ms")
    print(f"      Speedup:      {speedup:.1f}x faster")


if __name__ == "__main__":
    convert_isolation_forest()
    convert_xgboost()
    benchmark()
