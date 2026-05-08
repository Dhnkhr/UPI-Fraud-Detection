"""
144_Hz Copilot — Model Store & Startup
Loads all models once at boot, warms them up for consistent latency,
and seeds the in-memory feature store with historical user profiles.
"""

import json
import os
import numpy as np
import joblib
from config import ISO_MODEL_PATH, XGB_MODEL_PATH, BLACKLIST_PATH, METRICS_PATH, DATASET_PATH


class ModelStore:
    """Singleton container for loaded models and metadata."""
    iso_model = None
    xgb_model = None
    metrics: dict = {}
    ready: bool = False


store = ModelStore()


def load_all():
    """Load models, blacklist, feature store, and metrics into memory. Warmup for JIT."""
    from models.rule_engine import load_blacklist
    from services.feature_store import feature_store

    print("[startup] Loading blacklist...")
    blacklist = load_blacklist(BLACKLIST_PATH)
    print(f"[startup] Blacklist: {len(blacklist)} VPAs")

    print("[startup] Loading IsolationForest...")
    store.iso_model = joblib.load(ISO_MODEL_PATH)

    print("[startup] Loading XGBoost...")
    store.xgb_model = joblib.load(XGB_MODEL_PATH)

    # Warmup — first sklearn/xgboost predict has JIT overhead
    print("[startup] Warming up models...")
    dummy = np.zeros((1, 9))
    store.iso_model.decision_function(dummy)
    store.xgb_model.predict_proba(dummy)
    store.iso_model.decision_function(dummy)  # second warmup pass
    store.xgb_model.predict_proba(dummy)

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

    store.ready = True
    print("[startup] All models loaded and warmed up!")
