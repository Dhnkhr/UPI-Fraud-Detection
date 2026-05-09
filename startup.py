"""
144_Hz Copilot — Model Store & Startup
Loads ONNX Runtime models for ultra-fast inference, warms them up,
and seeds the in-memory feature store with historical user profiles.
"""

import json
import os
import time
import numpy as np
from config import ISO_MODEL_PATH, XGB_MODEL_PATH, BLACKLIST_PATH, METRICS_PATH, DATASET_PATH, MODEL_DIR

# ONNX model paths (converted from sklearn/xgboost)
ONNX_ISO_PATH = os.path.join(MODEL_DIR, "iso_forest.onnx")
ONNX_XGB_PATH = os.path.join(MODEL_DIR, "xgb_model.onnx")


class ModelStore:
    """Singleton container for loaded models and metadata."""
    iso_model = None
    xgb_model = None
    metrics: dict = {}
    ready: bool = False
    using_onnx: bool = False


store = ModelStore()


def load_all():
    """Load models, blacklist, feature store, and metrics into memory. Warmup for JIT."""
    from models.rule_engine import load_blacklist
    from services.feature_store import feature_store

    print("[startup] Loading blacklist...")
    blacklist = load_blacklist(BLACKLIST_PATH)
    print(f"[startup] Blacklist: {len(blacklist)} VPAs")

    dummy = np.zeros((1, 16), dtype=np.float32)  # V3: 16 features

    # ── Try ONNX Runtime first (4-5x faster) ──────────────
    if os.path.exists(ONNX_ISO_PATH) and os.path.exists(ONNX_XGB_PATH):
        try:
            import onnxruntime as ort

            print("[startup] Loading ONNX Runtime models...")
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            store.iso_model = ort.InferenceSession(ONNX_ISO_PATH, opts)
            store.xgb_model = ort.InferenceSession(ONNX_XGB_PATH, opts)
            store.using_onnx = True

            # Warmup ONNX sessions
            print("[startup] Warming up ONNX sessions (10 passes)...")
            iso_name = store.iso_model.get_inputs()[0].name
            xgb_name = store.xgb_model.get_inputs()[0].name
            for _ in range(10):
                store.iso_model.run(None, {iso_name: dummy})
                store.xgb_model.run(None, {xgb_name: dummy})

            # Benchmark
            t0 = time.perf_counter()
            store.iso_model.run(None, {iso_name: dummy})
            iso_ms = round((time.perf_counter() - t0) * 1000, 2)
            t0 = time.perf_counter()
            store.xgb_model.run(None, {xgb_name: dummy})
            xgb_ms = round((time.perf_counter() - t0) * 1000, 2)
            print(f"[startup] ONNX warmed — ISO: {iso_ms}ms, XGB: {xgb_ms}ms")
        except ImportError:
            print("[startup] onnxruntime not installed, falling back to sklearn...")
            store.using_onnx = False
    else:
        print("[startup] ONNX models not found, using sklearn/joblib...")

    # ── Fallback: sklearn/joblib ──────────────────────────
    if not store.using_onnx:
        import joblib

        print("[startup] Loading sklearn models...")
        store.iso_model = joblib.load(ISO_MODEL_PATH)
        store.xgb_model = joblib.load(XGB_MODEL_PATH)

        print("[startup] Warming up sklearn models (10 passes)...")
        for _ in range(10):
            store.iso_model.decision_function(dummy)
            store.xgb_model.predict_proba(dummy)

        t0 = time.perf_counter()
        store.iso_model.decision_function(dummy)
        iso_ms = round((time.perf_counter() - t0) * 1000, 2)
        t0 = time.perf_counter()
        store.xgb_model.predict_proba(dummy)
        xgb_ms = round((time.perf_counter() - t0) * 1000, 2)
        print(f"[startup] sklearn warmed — ISO: {iso_ms}ms, XGB: {xgb_ms}ms")

    # ── Seed Feature Store from training data ──────────────
    if os.path.exists(DATASET_PATH):
        import pandas as pd
        print("[startup] Seeding feature store from training CSV...")
        df = pd.read_csv(DATASET_PATH, usecols=["vpa", "amount"])
        n_profiles = feature_store.seed_from_dataframe(df)
        print(f"[startup] Feature store seeded — {n_profiles:,} user profiles loaded")
    else:
        print("[startup] No training CSV found — feature store starts empty")

    # Load metrics
    try:
        with open(METRICS_PATH, "r") as f:
            store.metrics = json.load(f)
        print(f"[startup] Metrics loaded — F1={store.metrics.get('f1_score', 'N/A')}")
    except FileNotFoundError:
        store.metrics = {}

    engine = "ONNX Runtime" if store.using_onnx else "sklearn"
    store.ready = True
    print(f"[startup] All models loaded ({engine}) and warmed up!")
